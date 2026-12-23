import { useLayoutEffect, useRef } from 'react'

const MAX = 300

export default function AskForm({ asked, value, onChange, onSubmit, loading }) {
  const field = useRef(null)

  // Grow with the text so a long question stays fully visible.
  useLayoutEffect(() => {
    const el = field.current
    const fit = () => {
      el.style.height = 'auto'
      el.style.height = `${el.scrollHeight}px`
    }
    fit()
    document.fonts?.ready.then(fit)
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [value])

  function submit(e) {
    e.preventDefault()
    if (value.trim() && !loading) onSubmit(value)
    else field.current.focus()
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) submit(e)
  }

  return (
    <form className="ask" onSubmit={submit}>
      <label htmlFor="question">Your question</label>
      <div className="ask-row">
        <textarea
          id="question"
          ref={field}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value.replace(/\n/g, ' '))}
          onKeyDown={handleKeyDown}
          placeholder={asked ? 'Ask another question' : 'What has Gabriel built?'}
          autoComplete="off"
          enterKeyHint="send"
          maxLength={MAX}
        />
        <button className="button" type="submit" aria-disabled={loading}>
          {loading ? 'Asking' : 'Ask'}
        </button>
      </div>
      {value.length > MAX - 60 && (
        <p className="ask-count">{MAX - value.length} characters left</p>
      )}
    </form>
  )
}
