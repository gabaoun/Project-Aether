import { useCallback, useEffect, useRef, useState } from 'react'

// The free host can take about a minute to wake and the workflow itself stops
// at 75 seconds, so give both a chance before giving up.
const TIMEOUT_MS = 180_000

function describeError(status, detail) {
  const message = typeof detail === 'string' ? detail : null
  if (status === 429) {
    return {
      title: 'The free tier needs a short break',
      message: message || 'The free model quota is used up for now. Please try again in a minute.',
    }
  }
  if (status === 504 && message) {
    return { title: 'The answer took too long', message }
  }
  if (status === 502 || status === 503 || status === 504) {
    return {
      title: 'The server is not ready yet',
      message: 'It may still be starting. Wait a few seconds, then try again.',
    }
  }
  return {
    title: 'That question did not go through',
    message: message || `The server answered with error ${status}.`,
  }
}

/**
 * The /query request cycle. `current` is the question on display:
 * { id, question, status: 'loading' | 'done' | 'error', awake, startedAt, ... }.
 * `awake` turns true when /health replies, which tells a sleeping server apart
 * from a slow answer. Finished answers move to `earlier` when a new one starts.
 */
export function useAetherQuery() {
  const [current, setCurrent] = useState(null)
  const [earlier, setEarlier] = useState([])
  const currentRef = useRef(null)
  const controllerRef = useRef(null)
  const idRef = useRef(0)

  const show = useCallback((entry) => {
    currentRef.current = entry
    setCurrent(entry)
  }, [])

  const patch = useCallback((id, changes) => {
    if (currentRef.current?.id === id) show({ ...currentRef.current, ...changes })
  }, [show])

  const ask = useCallback(async (question) => {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller

    const previous = currentRef.current
    if (previous?.status === 'done') {
      setEarlier((list) => [previous, ...list.filter((e) => e.question !== previous.question)])
    }

    const id = ++idRef.current
    show({ id, question, status: 'loading', awake: false, startedAt: Date.now() })

    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, TIMEOUT_MS)

    fetch('/health', { signal: controller.signal, cache: 'no-store' })
      .then((res) => res.ok && patch(id, { awake: true }))
      .catch(() => {})

    try {
      const res = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: question }),
        signal: controller.signal,
      })
      // A proxy error page is not JSON; its status still says what happened.
      const data = await res.json().catch(() => null)
      if (!res.ok || typeof data?.answer !== 'string') {
        patch(id, { status: 'error', error: describeError(res.status, data?.detail) })
        return
      }
      patch(id, {
        status: 'done',
        answer: data.answer,
        sources: data.source_nodes || [],
        fromCache: Boolean(data.from_cache),
        seconds: (Date.now() - currentRef.current.startedAt) / 1000,
      })
    } catch {
      if (controller.signal.aborted && !timedOut) return
      patch(id, {
        status: 'error',
        error: timedOut
          ? { title: 'No answer after three minutes', message: 'The server may be stuck. Try again in a moment.' }
          : { title: 'Could not reach the server', message: 'Check your connection. The server may also be starting, so try again shortly.' },
      })
    } finally {
      clearTimeout(timer)
    }
  }, [patch, show])

  const cancel = useCallback(() => {
    controllerRef.current?.abort()
    show(null)
  }, [show])

  useEffect(() => () => controllerRef.current?.abort(), [])

  return { ask, cancel, current, earlier }
}
