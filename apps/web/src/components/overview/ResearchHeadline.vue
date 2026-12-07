<script setup lang="ts">
  import { computed } from 'vue'
  import CountUp from '@/components/shared/CountUp.vue'
  import type { ClassifierMetricsRow } from '@/api/arima'
  import { FRONTEND_TO_MANIFEST_KEY, type Manifest } from '@/api/manifest'
  import { COMMODITIES } from '@/lib/constants'
  import type { CommodityKey } from '@/types/commodity'

  const props = defineProps<{
    metrics: Record<string, ClassifierMetricsRow>
    manifest: Manifest
    won: number
    compared: number
  }>()

  const KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']
  const sgn = (v: number) => `${v < 0 ? '-' : '+'}${Math.abs(v).toFixed(2)}`

  const stats = computed(() =>
    KEYS.flatMap(k => {
      const m = props.metrics[k]
      if (!m) return []
      const ci = m.ci95?.roc_auc
      const d = props.manifest.commodities?.[FRONTEND_TO_MANIFEST_KEY[k]]?.classifier?.ablation
        ?.delta_all_vs_price?.roc_auc
      return [{
        key: k,
        name: COMMODITIES[k].name,
        roc: m.testRoc.toFixed(2),
        ci: ci ? `95% CI ${ci[0].toFixed(2)} to ${ci[1].toFixed(2)}` : '',
        tension: d?.value != null && d.ci95 ? `Tension indices on top of prices ${sgn(d.value)} (CI ${sgn(d.ci95[0])} to ${sgn(d.ci95[1])})` : '',
      }]
    }),
  )
</script>

<template>
  <section class="card headline" aria-label="Research answer" v-reveal>
    <p class="label">Research finding</p>
    <h2 class="claim">Conflict and climate move commodity markets. Prices register it first.</h2>
    <p class="body">
      Geopolitical and climate shocks reach oil, wheat and gas prices, as the 2026 Strait of Hormuz
      disruption shows. The earliest reliable warning of a monthly shock sits in the prices
      themselves: markets react within days, while monthly conflict and disaster indices update
      later, and the Granger links run from prices to the risk indices.
    </p>
    <p class="body next">
      TensionIndex is a multi-commodity framework for measuring how conflict and climate reach
      prices, built to take faster signals next: daily news, shipping chokepoints and satellite crop
      data.
    </p>

    <div class="stats">
      <div v-for="s in stats" :key="s.key" class="stat">
        <span class="label"><i class="dot" :style="{ background: COMMODITIES[s.key].color }" />{{ s.name }} ROC-AUC</span>
        <span class="big figure"><CountUp :text="s.roc" /></span>
        <span class="sub num">{{ s.ci }}</span>
        <span class="sub num">{{ s.tension }}</span>
      </div>
      <div v-if="compared" class="stat">
        <span class="label">Reference points surpassed</span>
        <span class="big figure"><CountUp :text="String(won)" /><span class="of"> of {{ compared }}</span></span>
        <span class="sub">Published results beaten on the same metric.</span>
        <RouterLink to="/methodology" class="link sub">See Methodology</RouterLink>
      </div>
    </div>
  </section>
</template>

<style scoped>
  .headline {
    padding: var(--s-6);
  }
  .claim {
    max-width: 22ch;
    margin-top: var(--s-3);
    font-family: var(--font-display);
    font-size: clamp(30px, 4vw, 52px);
    font-weight: 600;
    letter-spacing: -0.035em;
    line-height: 1.05;
    color: var(--ink);
  }
  .next {
    margin-top: var(--s-2);
    color: var(--ink);
  }
  .body {
    max-width: 68ch;
    margin-top: var(--s-4);
    font-size: var(--fs-md);
    line-height: 1.6;
    color: var(--ink-2);
  }
  .stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    margin-top: var(--s-6);
    border-top: 1px solid var(--line-2);
  }
  .stat {
    display: flex;
    flex-direction: column;
    gap: var(--s-1);
    min-width: 0;
    padding: var(--s-4) var(--s-4) 0;
  }
  .stat:first-child {
    padding-left: 0;
  }
  .stat + .stat {
    border-left: 1px solid var(--line);
  }
  .label {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }
  .big {
    margin-top: var(--s-2);
    font-size: clamp(44px, 5vw, 72px);
    font-weight: 500;
  }
  .of {
    font-size: 0.4em;
    color: var(--ink-3);
    letter-spacing: 0;
  }
  .sub {
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }

  @media (max-width: 1099px) {
    .stats {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .stat:nth-child(odd) {
      padding-left: 0;
      border-left: none;
    }
    .stat:nth-child(n + 3) {
      margin-top: var(--s-4);
      border-top: 1px solid var(--line);
    }
  }
  @media (max-width: 479px) {
    .headline {
      padding: var(--s-5);
    }
    .stats {
      grid-template-columns: minmax(0, 1fr);
    }
    .stat,
    .stat + .stat {
      padding-left: 0;
      border-left: none;
    }
    .stat + .stat {
      margin-top: var(--s-4);
      border-top: 1px solid var(--line);
    }
  }
</style>
