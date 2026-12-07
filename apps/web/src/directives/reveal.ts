import type { Directive } from 'vue'

// v-reveal: fade and rise once when scrolled into view. Elements that become visible together stagger.
const STEP = 70
const MAX_DELAY = 280
const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

let io: IntersectionObserver | null = null

function observer() {
  io ??= new IntersectionObserver(
    entries => {
      const hits = entries
        .filter(e => e.isIntersecting)
        .map(e => e.target as HTMLElement)
        .sort((a, b) => {
          const [ra, rb] = [a.getBoundingClientRect(), b.getBoundingClientRect()]
          return ra.top - rb.top || ra.left - rb.left
        })
      hits.forEach((el, i) => {
        io!.unobserve(el)
        el.style.setProperty('--reveal-delay', `${Math.min(i * STEP, MAX_DELAY)}ms`)
        el.classList.add('in')
        const done = (e: TransitionEvent) => {
          if (e.target !== el || e.propertyName !== 'opacity') return
          el.removeEventListener('transitionend', done)
          el.classList.remove('reveal', 'in')
          el.style.removeProperty('--reveal-delay')
        }
        el.addEventListener('transitionend', done)
      })
    },
    { rootMargin: '0px 0px -40px 0px' }
  )
  return io
}

export const vReveal: Directive<HTMLElement> = {
  beforeMount(el) {
    if (!reduced() && 'IntersectionObserver' in window) el.classList.add('reveal')
  },
  mounted(el) {
    if (el.classList.contains('reveal')) observer().observe(el)
  },
  beforeUnmount(el) {
    io?.unobserve(el)
  },
}
