import { Cloud, Cpu, ShieldCheck, Radio } from 'lucide-react'

const steps = [
  { icon: Cpu, title: 'The edge decides', text: 'A small model on the device turns each 30 s window into one decision (a sleep stage). The raw signal never leaves the device.' },
  { icon: Radio, title: 'Send only on change', text: 'If the decision equals the one the cloud already holds, nothing is sent. A heartbeat every 20 windows keeps the cloud in step.' },
  { icon: ShieldCheck, title: 'Certify the flickers', text: 'A one-window flicker is also kept silent when a model predicts it will not persist. A calibration step (CRC) sets how aggressive that may be.' },
  { icon: Cloud, title: 'The cloud holds the label', text: 'Until the next frame arrives, the cloud keeps the last decision it was sent and uses it for the window.' },
]

export function HowItWorks() {
  return <section className="panel" aria-labelledby="how-title">
    <div className="panel-heading"><div><div className="eyebrow">FOR EVERYONE</div><h2 id="how-title">How it works</h2></div></div>
    <ol className="steps">{steps.map(({ icon: Icon, title, text }, i) => <li key={title}><span className="step-no">{i + 1}</span><Icon size={20} aria-hidden="true" /><h3>{title}</h3><p>{text}</p></li>)}</ol>
    <div className="guarantee" role="note"><h3>What is guaranteed, and what is not</h3>
      <p>For a new participant, the expected share of windows where the cloud's held label differs from the edge model's decision (f_raw) is at most α, assuming participants are exchangeable and every frame is delivered. This is agreement with f_raw, not accuracy against the true sleep stage.</p>
      <p>It bounds an expectation, not a single night and not a single fold. Lost or late frames are reported separately as deadline events. This method (E3Δ, ADR 0033) was decided after the confirmatory results were seen, so it is exploratory.</p></div>
  </section>
}
