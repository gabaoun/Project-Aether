import { STEPS } from '../content.js'

// Rooms in STEPS order: [x, y, width, height].
const ROOMS = [
  [40, 30, 200, 380],
  [240, 30, 220, 190],
  [460, 30, 220, 190],
  [460, 220, 220, 190],
  [240, 220, 220, 190],
]

const MAIN_ROUTE = 'M0 96H654V310H350V452'
const CACHE_ROUTE = 'M96 96V452'
const RETRY_ROUTE = 'M614 310V140'

/** The pipeline as a floor plan: one room per step, doors where a question can pass. */
export default function FloorPlan({ moving = false, active = null, detailed = false }) {
  return (
    <svg
      className={`plan${moving ? ' plan-moving' : ''}${detailed ? ' plan-detailed' : ''}`}
      viewBox="0 0 700 470"
      aria-hidden="true"
      focusable="false"
    >
      {ROOMS.map(([x, y, w, h], i) => (
        <rect
          key={STEPS[i].id}
          className={`plan-room${active === STEPS[i].id ? ' is-active' : ''}`}
          x={x} y={y} width={w} height={h}
        />
      ))}
      <path className="plan-route plan-route-side" d={CACHE_ROUTE} />
      <path className="plan-route plan-route-side" d={RETRY_ROUTE} />
      <path className="plan-route-main" d={MAIN_ROUTE} />
      <path className="plan-arrow" d="M340 440l10 14 10-14M86 440l10 14 10-14M604 152l10-14 10 14" />
      {/* Walls, broken where there is a door. */}
      <path
        className="plan-walls"
        d="M40 66V30H680V410H380M320 410H126M66 410H40V126
           M240 30V66M240 126V410
           M460 30V66M460 126V280M460 340V410
           M240 220H580"
      />
      {ROOMS.map(([x, y], i) => (
        <g key={STEPS[i].id}>
          <text className="plan-number" x={x + (i === 0 ? 100 : 24)} y={y + (i === 0 ? 210 : i < 3 ? 160 : 48)}>{i + 1}</text>
          <text className="plan-name" x={x + (i === 0 ? 100 : 54)} y={y + (i === 0 ? 244 : i < 3 ? 160 : 48)}>{STEPS[i].name}</text>
        </g>
      ))}
    </svg>
  )
}
