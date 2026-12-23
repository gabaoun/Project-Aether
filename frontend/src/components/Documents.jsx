import { DOCUMENTS, documentUrl } from '../content.js'

/** The six documents; the ones behind the answer on display are marked. */
export default function Documents({ used }) {
  return (
    <aside className={`documents${used.length ? ' has-used' : ''}`} aria-labelledby="documents-title">
      <h2 id="documents-title">What it has read</h2>
      <ul>
        {DOCUMENTS.map((doc) => {
          const isUsed = used.includes(doc.file)
          return (
            <li key={doc.file} className={isUsed ? 'is-used' : undefined}>
              <a href={documentUrl(doc.file)} target="_blank" rel="noopener noreferrer">
                <span className="doc-title">{doc.title}</span>
                <span className="doc-file">{doc.file}</span>
                {isUsed && <span className="doc-used">Read for this answer</span>}
              </a>
            </li>
          )
        })}
      </ul>
    </aside>
  )
}
