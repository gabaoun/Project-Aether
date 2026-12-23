import { useEffect, useRef } from 'react'
import { DOCUMENTS, documentUrl } from '../content.js'

const TOKEN_RE = /(\*\*.+?\*\*|`[^`]+`|https?:\/\/[^\s)`]+)/

/** One line of Markdown source, lightly coloured. The text stays as written. */
function Line({ text }) {
  if (/^#{1,6}\s/.test(text)) return <span className="md-head">{text}</span>
  return text.split(TOKEN_RE).map((part, i) => {
    if (i % 2 === 0) return part
    if (part.startsWith('**')) return <span key={i} className="md-strong">{part}</span>
    if (part.startsWith('`')) return <span key={i} className="md-code">{part}</span>
    return <a key={i} href={part} target="_blank" rel="noopener noreferrer">{part}</a>
  })
}

/** The files Aether searches; the ones behind the answer on display are marked. */
export default function Documents({ panelRef, open, onOpen, used }) {
  const tabs = useRef({})
  const pane = useRef(null)
  const doc = DOCUMENTS.find((d) => d.file === open)

  useEffect(() => { pane.current.scrollTop = 0 }, [open])

  function handleKeyDown(e, i) {
    const last = DOCUMENTS.length - 1
    const next = {
      ArrowDown: i === last ? 0 : i + 1,
      ArrowUp: i === 0 ? last : i - 1,
      Home: 0,
      End: last,
    }[e.key]
    if (next === undefined) return
    e.preventDefault()
    onOpen(DOCUMENTS[next].file)
    tabs.current[DOCUMENTS[next].file].focus()
  }

  return (
    <section className="documents" aria-label="Documents" ref={panelRef}>
      <p className="why">
        {used.length > 0
          ? <>Files marked <i>used</i> were sent to the model for this answer.</>
          : 'These are the files Aether searches. Each answer marks the ones it used.'}
      </p>
      <div className="files" role="tablist" aria-label="Files" aria-orientation="vertical">
        {DOCUMENTS.map(({ file }, i) => (
          <button
            key={file}
            ref={(el) => { tabs.current[file] = el }}
            type="button"
            role="tab"
            id={`tab-${file}`}
            aria-controls="document"
            aria-selected={file === open}
            tabIndex={file === open ? 0 : -1}
            onClick={() => onOpen(file)}
            onKeyDown={(e) => handleKeyDown(e, i)}
          >
            {file}{used.includes(file) && <> <i>used</i></>}
          </button>
        ))}
      </div>
      <div className="pane" ref={pane} role="tabpanel" id="document" aria-labelledby={`tab-${open}`} tabIndex={0}>
        {doc.lines.map((text, i) => (
          <div className="ln" key={`${open}-${i}`}>
            <span aria-hidden="true">{i + 1}</span>
            <code><Line text={text} /></code>
          </div>
        ))}
      </div>
      <p className="foot">
        <a href={documentUrl(open)} target="_blank" rel="noopener noreferrer">Open {open} on GitHub</a>
      </p>
    </section>
  )
}
