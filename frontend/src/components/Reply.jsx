import { useEffect, useRef, useState } from 'react'
import AnswerText from './AnswerText.jsx'
import { DOCUMENTS } from '../content.js'

export const formatSeconds = (s) => `${s < 10 ? s.toFixed(1) : Math.round(s)} s`

function useElapsed(startedAt) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return Math.max(0, Math.floor((now - startedAt) / 1000))
}

function Loading({ entry, onCancel }) {
  const elapsed = useElapsed(entry.startedAt)
  let text = 'Searching the documents and writing an answer.'
  if (!entry.awake && elapsed >= 3) {
    text = 'Waking the server. The free host sleeps when nobody is using it and can take a minute to start. Your question is already in line.'
  } else if (elapsed >= 25) {
    text = 'This one is slower than usual. The server is up and still working on it.'
  }
  return (
    <>
      <div className="meta">
        <b>{elapsed} s</b>
        <span>waiting</span>
        <button type="button" className="text-button" onClick={onCancel}>Cancel</button>
      </div>
      <h2 className="q">{entry.question}</h2>
      <p className="note" role="status">{text}</p>
    </>
  )
}

function CopyButton({ text }) {
  const [label, setLabel] = useState('Copy answer')
  const timer = useRef()
  useEffect(() => () => clearTimeout(timer.current), [])

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setLabel('Copied')
    } catch {
      setLabel('Copy failed')
    }
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setLabel('Copy answer'), 2000)
  }

  return <button type="button" className="text-button" onClick={copy} aria-live="polite">{label}</button>
}

function Sources({ files, onOpen }) {
  if (files.length === 0) return null
  return (
    <div className="sources">
      <h3>Sources</h3>
      <ul>
        {files.map((file) => (
          <li key={file}>
            {DOCUMENTS.some((d) => d.file === file)
              ? <button type="button" onClick={() => onOpen(file)}>{file}</button>
              : file}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function Answer({ entry, onOpen, copy = false }) {
  return (
    <div className="answer">
      <AnswerText text={entry.answer} />
      <Sources files={entry.sources} onOpen={onOpen} />
      {copy && <CopyButton text={entry.answer} />}
    </div>
  )
}

export default function Reply({ entry, onCancel, onRetry, onOpen }) {
  return (
    <section className={`reply is-${entry.status}`} aria-label="Answer" aria-busy={entry.status === 'loading'}>
      {entry.status === 'loading' && <Loading key={entry.id} entry={entry} onCancel={onCancel} />}
      {entry.status === 'error' && (
        <>
          <h2 className="q">{entry.question}</h2>
          <div role="alert">
            <p className="error-title">{entry.error.title}</p>
            <p className="note">{entry.error.message}</p>
          </div>
          <button type="button" className="text-button" onClick={onRetry}>Try again</button>
        </>
      )}
      {entry.status === 'done' && (
        <>
          <div className="meta">
            <b>{formatSeconds(entry.seconds)}</b>
            {entry.fromCache && <span>saved answer</span>}
            <CopyButton text={entry.answer} />
          </div>
          <h2 className="q">{entry.question}</h2>
          <Answer entry={entry} onOpen={onOpen} />
        </>
      )}
    </section>
  )
}
