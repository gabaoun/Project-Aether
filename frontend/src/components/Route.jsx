import { STEPS, codeUrl } from '../content.js'

/** What the server does with a question, one row per step, each with its code. */
export default function Route() {
  return (
    <section className="frame route" aria-labelledby="route-title">
      <h2 id="route-title">What happens to a question</h2>
      <ol>
        {STEPS.map((step) => (
          <li key={step.title}>
            <h3>{step.title}</h3>
            <p>{step.text}</p>
            <a href={codeUrl(step.source)} target="_blank" rel="noopener noreferrer">{step.source}</a>
          </li>
        ))}
      </ol>
      <p className="limits">
        The answer can still be wrong, so check it against the documents. Aether is told to decline
        questions about private life and anything off topic. Personal data in the documents, such as
        phone numbers, is masked when they load.
      </p>
    </section>
  )
}
