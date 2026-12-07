<script setup lang="ts">
  import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
  import { useRoute } from 'vue-router'
  import { useMediaQuery, useScrollLock } from '@vueuse/core'
  import { Activity, CalendarRange, Clock3, FileText, Globe, LayoutGrid, Menu, UserRound, X } from '@lucide/vue'
  import { fetchManifest, type Manifest } from '@/api/manifest'
  import { monthLabel, toTime } from '@/composables/useChartDefaults'

  const route = useRoute()

  // Below 900px the sidebar becomes a drawer under an opaque top bar.
  const isMobile = useMediaQuery('(max-width: 899px)')
  const open = ref(false)
  const menuBtn = ref<HTMLButtonElement | null>(null)
  const drawer = ref<HTMLElement | null>(null)
  const locked = useScrollLock(typeof document === 'undefined' ? null : document.body)

  const close = (refocus = false) => {
    open.value = false
    if (refocus) menuBtn.value?.focus()
  }
  const FOCUSABLE = 'a[href], button, [tabindex="0"]'
  function onKey(e: KeyboardEvent) {
    if (e.key === 'Escape') return close(true)
    if (e.key !== 'Tab') return
    const items = [menuBtn.value, ...(drawer.value?.querySelectorAll<HTMLElement>(FOCUSABLE) ?? [])].filter(Boolean) as HTMLElement[]
    const first = items[0]
    const last = items[items.length - 1]
    if (e.shiftKey && document.activeElement === first) (e.preventDefault(), last.focus())
    else if (!e.shiftKey && document.activeElement === last) (e.preventDefault(), first.focus())
  }
  watch(open, async v => {
    locked.value = v
    if (v) {
      document.addEventListener('keydown', onKey)
      await nextTick()
      drawer.value?.querySelector<HTMLElement>('.nav-item')?.focus()
    } else document.removeEventListener('keydown', onKey)
  })
  watch(isMobile, m => m || close())
  watch(() => route.path, () => close())
  onBeforeUnmount(() => {
    document.removeEventListener('keydown', onKey)
    locked.value = false
  })

  const navItems = [
    { id: 'overview', label: 'Overview', path: '/', icon: LayoutGrid },
    { id: 'drilldown', label: 'Drill-Down', path: '/drilldown', icon: Activity },
    { id: 'gti', label: 'Tension Index', path: '/gti', icon: Globe },
    { id: 'events', label: 'Events', path: '/events', icon: CalendarRange },
    { id: 'methodology', label: 'Methodology', path: '/methodology', icon: FileText },
    { id: 'about', label: 'About', path: '/about', icon: UserRound },
  ]

  // Data vintage from the pipeline manifest: this dashboard is a snapshot, not a live feed.
  const manifest = ref<Manifest | null>(null)
  onMounted(async () => {
    try {
      manifest.value = await fetchManifest()
    } catch {
      manifest.value = null
    }
  })
  const SOURCE_LABEL: Record<string, string> = {
    pink_sheet: 'World Bank Pink Sheet prices',
    fred_brent: 'FRED Brent (monthly)',
    'daily.brent': 'Daily Brent',
    'daily.wheat': 'Daily wheat futures',
    'daily.natgas': 'Daily TTF gas futures',
    acled: 'ACLED conflict events',
    emdat: 'EM-DAT disasters',
    'exog.gpr': 'Geopolitical risk (GPR)',
    'exog.gpr_countries': 'GPR by country',
    'exog.gepu': 'Global policy uncertainty (GEPU)',
    'exog.inventories': 'US inventories',
    'exog.enso': 'ENSO',
    'exog.fao': 'FAO food prices',
    'exog.rig': 'Rig count',
    'exog.vix': 'VIX',
    'exog.emdat_groups': 'EM-DAT disaster groups',
  }
  const month = (iso?: string | null) => (iso ? monthLabel(toTime(iso.slice(0, 7))) : null)
  const snapshot = computed(() => {
    const m = manifest.value
    if (!m) return null
    const v = m.data_vintages ?? {}
    const priceMonths = ['pink_sheet', 'fred_brent']
      .map(k => v[k]?.last_month)
      .filter((x): x is string => !!x)
      .sort()
    const prices = month(priceMonths[0])
    const conflict = month(v.acled?.last_month ?? m.feature_coverage_end)
    const run = m.generated
      ? new Date(m.generated).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
      : null
    const lines = Object.entries(v).map(
      ([k, d]) => `${SOURCE_LABEL[k] ?? k}: to ${month(d.last_month) ?? '-'}${d.updated_on ? ` (${d.updated_on})` : ''}`
    )
    if (m.feature_coverage_end) lines.push(`Conflict features complete to ${month(m.feature_coverage_end)}`)
    if (run) lines.push(`Model run ${run} (local time)`)
    const summary = ['Snapshot, not live', prices && `prices to ${prices}`, conflict && `conflict data to ${conflict}`, run && `model run ${run}`]
      .filter(Boolean)
      .join(' · ')
    return { prices, conflict, run, summary, details: lines.join('\n') }
  })

  const activeId = computed(() => {
    const p = route.path
    if (p === '/') return 'overview'
    return navItems.find(i => i.path !== '/' && p.startsWith(i.path))?.id ?? 'overview'
  })
</script>

<template>
  <header class="topbar">
    <RouterLink to="/" class="brand" aria-label="TensionIndex, overview">
      <span class="brand-mark" aria-hidden="true" />
      <span class="brand-name">TensionIndex</span>
    </RouterLink>
    <span v-if="snapshot" class="topbar-note">Snapshot, not live</span>
    <button
      ref="menuBtn"
      class="menu-btn"
      type="button"
      :aria-expanded="open"
      aria-controls="app-drawer"
      :aria-label="open ? 'Close menu' : 'Open menu'"
      @click="open = !open"
    >
      <X v-if="open" :size="20" :stroke-width="2" aria-hidden="true" />
      <Menu v-else :size="20" :stroke-width="2" aria-hidden="true" />
    </button>
  </header>
  <div class="scrim" :class="{ open }" aria-hidden="true" @click="close()" />

  <aside id="app-drawer" ref="drawer" class="sidebar" :class="{ open }" :aria-modal="isMobile && open ? 'true' : undefined" :role="isMobile ? 'dialog' : undefined" aria-label="Main menu">
    <RouterLink to="/" class="brand brand--side" aria-label="TensionIndex, overview">
      <span class="brand-mark" aria-hidden="true" />
      <span class="brand-text">
        <span class="brand-name">TensionIndex</span>
        <span class="brand-tag">Commodity Price Shock Intelligence</span>
      </span>
    </RouterLink>

    <nav aria-label="Main">
      <RouterLink
        v-for="item in navItems"
        :key="item.id"
        :to="item.path"
        class="nav-item"
        :class="{ active: activeId === item.id }"
        :aria-current="activeId === item.id ? 'page' : undefined"
        :title="item.label"
      >
        <component :is="item.icon" :size="18" :stroke-width="2" aria-hidden="true" />
        <span class="nav-label">{{ item.label }}</span>
      </RouterLink>
    </nav>

    <div v-if="snapshot" class="snapshot" tabindex="0" :title="snapshot.details" :aria-label="snapshot.summary">
      <span class="snap-head"><Clock3 :size="14" :stroke-width="2" aria-hidden="true" /><span class="snap-text">Snapshot, not live</span></span>
      <span v-if="snapshot.prices" class="snap-text">Prices to {{ snapshot.prices }}</span>
      <span v-if="snapshot.conflict" class="snap-text">Conflict data to {{ snapshot.conflict }}</span>
      <span v-if="snapshot.run" class="snap-text">Model run {{ snapshot.run }}</span>
    </div>
  </aside>
</template>

<style scoped>
  /* Opaque white rail: ink icons (18:1), ink-2 labels (9.9:1), active = filled ink pill. */
  .sidebar {
    position: fixed;
    inset: 0 auto 0 0;
    width: var(--sidebar-w);
    display: flex;
    flex-direction: column;
    gap: var(--s-7);
    padding: var(--s-6) var(--s-4);
    background: var(--surface);
    border-right: 1px solid var(--line-2);
    overflow-y: auto;
    z-index: 100;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: var(--s-3);
    padding: 0 var(--s-2);
    text-decoration: none;
    color: var(--ink);
  }
  /* The brand circle (from the owner's banner) as the product mark */
  .brand-mark {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
  }
  .brand-text {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .brand-name {
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }
  .brand-tag {
    font-size: var(--fs-2xs);
    line-height: 1.35;
    color: var(--ink-3);
  }

  nav {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .nav-item {
    display: flex;
    align-items: center;
    gap: var(--s-3);
    height: 42px;
    padding: 0 var(--s-3);
    border-radius: var(--r-md);
    color: var(--ink-2);
    font-size: var(--fs-base);
    font-weight: 500;
    text-decoration: none;
    white-space: nowrap;
    transition:
      background-color var(--dur-fast) var(--ease),
      color var(--dur-fast) var(--ease),
      transform var(--dur-fast) var(--ease);
  }
  .nav-item:active {
    transform: scale(0.98);
  }
  .nav-item svg {
    flex-shrink: 0;
    color: var(--ink);
  }
  .nav-item:hover {
    color: var(--ink);
    background: var(--surface-2);
  }
  .nav-item.active {
    color: var(--surface);
    background: var(--ink);
    font-weight: 600;
  }
  .nav-item.active svg {
    color: var(--surface);
  }
  .nav-item.active::after {
    content: '';
    width: 6px;
    height: 6px;
    margin-left: auto;
    border-radius: 50%;
    background: var(--accent-on-dark);
  }

  /* Data vintage, pinned to the bottom of the rail */
  .snapshot {
    margin-top: auto;
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: var(--s-3);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    background: var(--surface-2);
    font-size: var(--fs-2xs);
    line-height: 1.45;
    color: var(--ink-2);
    cursor: help;
  }
  .snap-head {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 2px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: var(--ink);
  }

  .topbar,
  .scrim {
    display: none;
  }

  /* Mid widths: icon rail; labels move to tooltips and stay in the accessibility tree. */
  @media (min-width: 900px) and (max-width: 1199px) {
    .sidebar {
      padding: var(--s-6) var(--s-3);
      align-items: center;
    }
    .brand {
      padding: 0;
    }
    .brand-text,
    .nav-label,
    .snap-text {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip: rect(0 0 0 0);
      white-space: nowrap;
    }
    .nav-item {
      width: 44px;
      justify-content: center;
      padding: 0;
    }
    .nav-item.active::after {
      display: none;
    }
    .snapshot {
      padding: var(--s-2);
      align-items: center;
    }
    .snap-head {
      margin: 0;
    }
  }

  /* Phones and small tablets: opaque top bar, menu button, slide-in drawer. */
  @media (max-width: 899px) {
    .topbar {
      position: fixed;
      inset: 0 0 auto 0;
      height: var(--topbar-h);
      display: flex;
      align-items: center;
      gap: var(--s-3);
      padding: 0 var(--s-4);
      background: var(--surface);
      border-bottom: 1px solid var(--line-2);
      z-index: 120;
    }
    .topbar .brand {
      padding: 0;
      margin-right: auto;
    }
    .topbar-note {
      font-size: var(--fs-2xs);
      font-weight: 600;
      color: var(--ink-2);
      white-space: nowrap;
    }
    .menu-btn {
      display: grid;
      place-items: center;
      width: 44px;
      height: 44px;
      margin-right: calc(var(--s-2) * -1);
      border: 0;
      border-radius: var(--r-md);
      background: none;
      color: var(--ink);
      cursor: pointer;
      transition:
        background-color var(--dur-fast) var(--ease),
        transform var(--dur-fast) var(--ease);
    }
    .menu-btn:hover {
      background: var(--surface-2);
    }
    .menu-btn:active {
      transform: scale(0.94);
    }

    .scrim {
      display: block;
      position: fixed;
      inset: var(--topbar-h) 0 0 0;
      background: rgba(22, 21, 19, 0.45);
      opacity: 0;
      visibility: hidden;
      transition:
        opacity var(--dur-base) var(--ease),
        visibility 0s linear var(--dur-base);
      z-index: 105;
    }
    .scrim.open {
      opacity: 1;
      visibility: visible;
      transition-delay: 0s;
    }

    .sidebar {
      inset: var(--topbar-h) auto 0 0;
      width: min(320px, 86vw);
      padding: var(--s-5) var(--s-4);
      border-right: 1px solid var(--line-2);
      transform: translateX(-100%);
      visibility: hidden;
      transition:
        transform var(--dur-base) var(--ease),
        visibility 0s linear var(--dur-base);
      z-index: 110;
      overscroll-behavior: contain;
    }
    .sidebar.open {
      transform: none;
      visibility: visible;
      transition-delay: 0s;
    }
    .brand--side {
      display: none;
    }
    .sidebar {
      gap: var(--s-5);
    }
  }
</style>
