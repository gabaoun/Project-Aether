import { parseMarkdown } from '../utils/parseMarkdown.js'

function Inline({ parts }) {
  return parts.map((part, i) => {
    if (part.type === 'strong') return <strong key={i}><Inline parts={part.children} /></strong>
    if (part.type === 'code') return <code key={i}>{part.text}</code>
    if (part.type === 'link') {
      return <a key={i} href={part.href} target="_blank" rel="noopener noreferrer">{part.text}</a>
    }
    return part.text
  })
}

export default function AnswerText({ text }) {
  return (
    <div className="answer-text">
      {parseMarkdown(text).map((block, i) => {
        if (block.type === 'p') return <p key={i}><Inline parts={block.content} /></p>
        const List = block.type
        return (
          <List key={i} start={block.start}>
            {block.items.map((item, j) => <li key={j}><Inline parts={item} /></li>)}
          </List>
        )
      })}
    </div>
  )
}
