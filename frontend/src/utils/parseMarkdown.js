// Minimal parser for RAG answers: paragraphs, lists, bold, inline code and
// links. It returns plain data that React renders as elements, so model output
// is never injected as HTML. Matches the subset the answer prompt allows.

const INLINE_RE = /\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>"'`)\]]+)/g

export function parseInline(text) {
  const parts = []
  let last = 0
  for (const m of text.matchAll(INLINE_RE)) {
    if (m.index > last) parts.push({ type: 'text', text: text.slice(last, m.index) })
    let end = m.index + m[0].length
    if (m[1] !== undefined) {
      parts.push({ type: 'strong', children: parseInline(m[1]) })
    } else if (m[2] !== undefined) {
      parts.push({ type: 'code', text: m[2] })
    } else if (m[3] !== undefined) {
      parts.push({ type: 'link', text: m[3], href: m[4] })
    } else {
      const url = m[5].replace(/[.,;:!?*]+$/, '')
      parts.push({ type: 'link', text: url.replace(/^https?:\/\//, ''), href: url })
      end = m.index + url.length
    }
    last = end
  }
  if (last < text.length) parts.push({ type: 'text', text: text.slice(last) })
  return parts
}

export function parseMarkdown(text) {
  const blocks = []
  let gap = true
  for (const line of (text || '').split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) {
      gap = true
      continue
    }
    const item = /^(?:([-*•])|(\d+)[.)])\s+(.*)$/.exec(trimmed)
    const previous = blocks[blocks.length - 1]
    if (item) {
      const type = item[2] ? 'ol' : 'ul'
      const content = parseInline(item[3])
      if (previous?.type === type) previous.items.push(content)
      else blocks.push({ type, start: item[2] ? Number(item[2]) : undefined, items: [content] })
    } else if (!gap && (previous?.type === 'ul' || previous?.type === 'ol')) {
      // A wrapped line belongs to the list item above it.
      previous.items[previous.items.length - 1].push({ type: 'text', text: ' ' }, ...parseInline(trimmed))
    } else {
      blocks.push({ type: 'p', content: parseInline(trimmed.replace(/^#{1,6}\s+/, '')) })
    }
    gap = false
  }
  return blocks
}
