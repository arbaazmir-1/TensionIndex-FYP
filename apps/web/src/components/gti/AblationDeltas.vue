<script setup lang="ts">
  import { computed } from 'vue'
  import { useArimaStore } from '@/stores/arima'
  import { ablationDeltasFor, ablationFor, signed3, ciText } from '@/lib/manifestPanels'

  const store = useArimaStore()
  const KEYS = [
    { key: 'oil', name: 'Brent', color: 'var(--oil)' },
    { key: 'wheat', name: 'Wheat', color: 'var(--wheat)' },
    { key: 'gas', name: 'Natural gas', color: 'var(--gas)' },
  ] as const

  const spans0 = (ci: [number, number]) => ci[0] <= 0 && ci[1] >= 0

  const panels = computed(() =>
    [['pr_auc', 'PR-AUC'], ['roc_auc', 'ROC-AUC']].map(([metric, label]) => {
      const rows = KEYS.flatMap(k => {
        const d = ablationDeltasFor(store.manifest, k.key).find(x => x.metric === metric)
        return d ? [{ ...k, ...d }] : []
      })
      const reach = Math.max(0.05, ...rows.map(r => Math.max(Math.abs(r.ci[0]), Math.abs(r.ci[1])))) * 1.1
      const pos = (v: number) => `${((v + reach) / (2 * reach)) * 100}%`
      return {
        metric,
        label,
        reach,
        rows: rows.map(r => ({
          ...r,
          left: pos(r.ci[0]),
          width: `${((r.ci[1] - r.ci[0]) / (2 * reach)) * 100}%`,
          dot: pos(r.value),
          null: spans0(r.ci),
        })),
      }
    }).filter(p => p.rows.length)
  )

  const allNull = computed(() => panels.value.length > 0 && panels.value.every(p => p.rows.every(r => r.null)))
  // Feature-group scores behind the deltas, straight from the manifest.
  const groups = computed(() =>
    KEYS.flatMap(k => {
      const a = ablationFor(store.manifest, k.key)
      return a ? [{ ...k, rows: a.rows }] : []
    })
  )
</script>

<template>
  <div v-if="panels.length">
    <p class="lede">
      <template v-if="allNull">
        Adding the tension block to a classifier changes nothing measurable. Every 95% interval for
        the change in out-of-window score spans zero.
      </template>
      <template v-else>
        Change in out-of-window score when the tension block is added to a price-only classifier, with 95% intervals.
      </template>
    </p>
    <div class="panels">
      <figure v-for="p in panels" :key="p.metric" class="panel">
        <div class="label">CHANGE IN {{ p.label }}, ALL FEATURES VS PRICE ONLY</div>
        <div v-for="r in p.rows" :key="r.key" class="row">
          <div class="name">{{ r.name }}</div>
          <div class="track" role="img" :aria-label="`${r.name} ${p.label} change ${signed3(r.value)} ${ciText(r.ci)}`">
            <span class="zero" />
            <span class="ci" :style="{ left: r.left, width: r.width, background: r.color }" />
            <span class="dot" :style="{ left: r.dot, background: r.color }" />
          </div>
          <div class="val num">{{ signed3(r.value) }} <span class="ci-text">{{ ciText(r.ci) }}</span></div>
        </div>
        <div class="axis num"><div class="axis-in"><span>{{ (-p.reach).toFixed(2) }}</span><span>0</span><span>+{{ p.reach.toFixed(2) }}</span></div></div>
      </figure>
    </div>

    <div class="table-scroll groups">
      <table class="data-table compact">
        <thead>
          <tr><th>Commodity</th><th>Feature group</th><th class="r">Features</th><th class="r">ROC-AUC</th><th class="r">PR-AUC</th><th class="r">Brier skill</th></tr>
        </thead>
        <tbody>
          <template v-for="g in groups" :key="g.key">
            <tr v-for="(r, i) in g.rows" :key="g.key + r.name">
              <td class="strong">{{ i === 0 ? g.name : '' }}</td>
              <td>{{ r.label }}</td>
              <td class="r">{{ r.nFeatures ?? '-' }}</td>
              <td class="r">{{ r.roc == null ? '-' : r.roc.toFixed(3) }}</td>
              <td class="r">{{ r.pr == null ? '-' : r.pr.toFixed(3) }}</td>
              <td class="r">{{ r.brierSkill == null ? '-' : r.brierSkill.toFixed(3) }}</td>
            </tr>
          </template>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
  .lede {
    max-width: 90ch;
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 600;
    line-height: 1.5;
    color: var(--ink);
  }
  .panels {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s-4);
    margin-top: var(--s-4);
  }
  .panel {
    min-width: 0;
    margin: 0;
    padding: var(--s-4) var(--s-5) var(--s-3);
    border: 1px solid var(--line-2);
    border-radius: var(--r-md);
    background: var(--surface);
  }
  .row {
    display: grid;
    grid-template-columns: 84px minmax(0, 1fr) 170px;
    align-items: center;
    gap: var(--s-3);
    margin-top: var(--s-4);
  }
  .name {
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
  }
  .track {
    position: relative;
    height: 22px;
  }
  .zero {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    border-left: 1px dashed var(--ink-3);
  }
  .ci {
    position: absolute;
    top: 9px;
    height: 4px;
    border-radius: var(--r-pill);
    opacity: 0.45;
  }
  .dot {
    position: absolute;
    top: 5px;
    width: 12px;
    height: 12px;
    margin-left: -6px;
    border-radius: 50%;
    border: 2px solid var(--surface);
  }
  .val {
    min-width: 0;
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
    text-align: right;
    white-space: nowrap;
  }
  .ci-text {
    font-weight: 400;
    color: var(--ink-3);
  }
  .axis {
    display: grid;
    grid-template-columns: 84px minmax(0, 1fr) 170px;
    gap: var(--s-3);
    margin-top: var(--s-2);
    font-size: var(--fs-2xs);
    color: var(--ink-3);
  }
  .axis-in {
    grid-column: 2;
    display: flex;
    justify-content: space-between;
  }
  .groups {
    margin-top: var(--s-5);
  }
  .data-table.compact th,
  .data-table.compact td {
    padding-top: 6px;
    padding-bottom: 6px;
    font-size: var(--fs-xs);
  }
  .data-table td.r,
  .data-table th.r {
    text-align: right;
  }
  @media (max-width: 899px) {
    .panels {
      grid-template-columns: minmax(0, 1fr);
    }
    .row {
      grid-template-columns: 70px minmax(0, 1fr);
    }
    .val {
      grid-column: 1 / -1;
      text-align: left;
    }
    .axis {
      grid-template-columns: 70px minmax(0, 1fr);
    }
    .axis-in {
      grid-column: 1 / -1;
    }
  }
</style>
