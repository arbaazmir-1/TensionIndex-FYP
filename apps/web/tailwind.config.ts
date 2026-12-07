import type { Config } from 'tailwindcss'

export default {
  content: ['./index.html', './src/**/*.{vue,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: 'var(--bg)',
        card: 'var(--card)',
        card2: 'var(--card2)',
        border: 'var(--border)',
        dark: 'var(--dark)',
        mid: 'var(--mid)',
        muted: 'var(--muted)',
        amber: 'var(--amber)',
        green: 'var(--green)',
        blue: 'var(--blue)',
        red: 'var(--red)',
        darkbg: 'var(--darkbg)',
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
        serif: ['Playfair Display', 'serif'],
      },
      borderRadius: {
        DEFAULT: '8px',
      },
    },
  },
  plugins: [],
} satisfies Config
