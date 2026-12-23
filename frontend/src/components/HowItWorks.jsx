import { useState } from 'react'
import FloorPlan from './FloorPlan.jsx'
import { REPO, STEPS, codeUrl } from '../content.js'

export default function HowItWorks() {
  const [active, setActive] = useState(null)

  return (
    <section className="how" id="how" aria-labelledby="how-title">
      <div className="how-head">
        <h2 id="how-title">The route from question to answer</h2>
        <p>
          Aether is a retrieval-augmented generation (RAG) engine. It looks up
          passages first, then writes from them. The route is a LlamaIndex
          Workflow behind a FastAPI endpoint.
        </p>
      </div>
      <figure className="how-plan">
        <FloorPlan detailed active={active} />
        <figcaption>
          <span className="key key-main">Every new question</span>
          <span className="key key-side">Saved answer, or a second search</span>
        </figcaption>
      </figure>
      <ol className="steps">
        {STEPS.map((step, i) => (
          <li
            key={step.id}
            onMouseEnter={() => setActive(step.id)}
            onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(step.id)}
            onBlur={() => setActive(null)}
          >
            <span className="step-number" aria-hidden="true">{i + 1}</span>
            <div>
              <h3>{step.title}</h3>
              <p>{step.text}</p>
              <a href={codeUrl(step.source)} target="_blank" rel="noopener noreferrer"><code>{step.source}</code></a>
            </div>
          </li>
        ))}
      </ol>
      <div className="limits">
        <h2>Before you rely on an answer</h2>
        <ul>
          <li>A model writes the answers and it can be wrong. Open the sources to check.</li>
          <li>It only knows the six documents. Personal data such as phone numbers is masked when they load.</li>
          <li>It is told to decline questions about private life and anything off topic.</li>
          <li>If the embedding service is down, all six documents go to the model instead of the closest passages.</li>
        </ul>
        <p className="limits-links">
          <a className="button" href={REPO} target="_blank" rel="noopener noreferrer">Read the code on GitHub</a>
          <a href="/docs" target="_blank" rel="noopener noreferrer">Try the API docs</a>
        </p>
      </div>
    </section>
  )
}
