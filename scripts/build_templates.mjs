// Builds the 15 reference diffraction patterns and the exit-wave inputs from a TEM-view checkout.
// TEM-view is by Roberto dos Reis (https://github.com/Advanced-EM/TEM-view); only its default
// specimens au, si and sto are used.
//
// node build_templates.mjs TEMVIEW_DIR OUT_DIR
//   OUT_DIR gets {au,si,sto}_{600,800,1000,1500,2000}.f32, wave0.f32 and optics.json.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [temview, out] = process.argv.slice(2)
if (!temview || !out) {
  console.error('usage: node build_templates.mjs TEMVIEW_DIR OUT_DIR')
  process.exit(2)
}
const mod = (name) => import(pathToFileURL(join(resolve(temview), 'js', name + '.js')))
const [{ Sim }, { defaultState }, ops, physics] = await Promise.all(['sim', 'state', 'ops', 'physics'].map(mod))
mkdirSync(out, { recursive: true })
const save = (name, data) => writeFileSync(join(out, name), data, { flag: 'wx' })

for (const material of ['au', 'si', 'sto']) {
  const state = defaultState()
  state.mode = 'tem'
  state.spec = 'au'
  state.kV = 200
  const sim = new Sim(state)
  ops.specState(state, sim, material)
  if (material === 'au') {
    const before = { corrector: state.corrector, csUnc: state.csUnc, fov: state.fov }
    Object.assign(state, { corrector: false, csUnc: 1.2, fov: 20 })
    const dx = sim.fovA() / 224
    const wave = physics.transmission(sim.maps({ n: 256, dx }).phase, 200)
    save('wave0.f32', Float32Array.from([...wave.re, ...wave.im]))
    save('optics.json', JSON.stringify([{ lam: sim.lam, spread: sim.focalSpread(), conv: sim.convTEM(), cs: sim.CsA(), dx }]))
    Object.assign(state, before)
  }
  ops.modeState(state, sim, 'diff')
  sim.computeDiff()
  for (const length of [600, 800, 1000, 1500, 2000]) {
    state.camL = length
    sim.resampleDiff()
    save(material + '_' + length + '.f32', sim.diffDisp.arr)
  }
}
