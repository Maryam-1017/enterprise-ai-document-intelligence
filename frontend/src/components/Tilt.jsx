import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * Pointer-tracked 3D tilt, the same motion language as the portfolio site.
 *
 * Three things it refuses to do, because each one makes a tilt feel cheap:
 *
 *  - It does not run on coarse pointers. A touch device has no hover, so the
 *    card would only ever tilt at the moment of a tap, which reads as a bug.
 *  - It does not run when the viewer asked for reduced motion. That request
 *    is checked live, not once at mount.
 *  - It does not animate during the move. A transition on a value that
 *    changes every pointer event makes the card lag behind the cursor; the
 *    easing belongs on the return to rest, which is what `resting` drives.
 *
 * Writes go straight to the node's style inside a rAF rather than through
 * React state, so dragging the pointer across a grid of cards does not queue
 * a re-render per card per frame.
 */
export default function Tilt({
  as: Tag = 'div',
  max = 7,
  lift = 6,
  sheen = true,
  className = '',
  children,
  ...rest
}) {
  const ref = useRef(null)
  const frame = useRef(0)
  const [resting, setResting] = useState(true)
  const [enabled, setEnabled] = useState(false)

  useEffect(() => {
    const fine = window.matchMedia?.('(hover: hover) and (pointer: fine)')
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    const update = () => setEnabled(Boolean(fine?.matches) && !still?.matches)

    update()
    fine?.addEventListener('change', update)
    still?.addEventListener('change', update)
    return () => {
      fine?.removeEventListener('change', update)
      still?.removeEventListener('change', update)
    }
  }, [])

  useEffect(() => () => cancelAnimationFrame(frame.current), [])

  const onPointerMove = useCallback(
    (event) => {
      if (!enabled) return
      const node = ref.current
      if (!node) return

      const rect = node.getBoundingClientRect()
      const px = (event.clientX - rect.left) / rect.width
      const py = (event.clientY - rect.top) / rect.height

      cancelAnimationFrame(frame.current)
      frame.current = requestAnimationFrame(() => {
        node.style.setProperty('--ry', `${(px - 0.5) * 2 * max}deg`)
        node.style.setProperty('--rx', `${(0.5 - py) * 2 * max}deg`)
        node.style.setProperty('--lift', `${lift}px`)
        node.style.setProperty('--mx', `${px * 100}%`)
        node.style.setProperty('--my', `${py * 100}%`)
      })
    },
    [enabled, max, lift],
  )

  const rest_ = useCallback(() => {
    cancelAnimationFrame(frame.current)
    const node = ref.current
    if (!node) return
    setResting(true)
    node.style.setProperty('--rx', '0deg')
    node.style.setProperty('--ry', '0deg')
    node.style.setProperty('--lift', '0px')
  }, [])

  if (!enabled) {
    return (
      <Tag ref={ref} className={`tilt ${className}`} {...rest}>
        {children}
      </Tag>
    )
  }

  return (
    <Tag
      ref={ref}
      className={`tilt ${resting ? '' : 'tilt--tracking'} ${className}`}
      onPointerMove={onPointerMove}
      onPointerEnter={() => setResting(false)}
      onPointerLeave={rest_}
      {...rest}
    >
      {sheen && <span className="tilt__sheen" aria-hidden="true" />}
      {children}
    </Tag>
  )
}
