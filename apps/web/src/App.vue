<script setup lang="ts">
  import AppSidebar from '@/components/layout/AppSidebar.vue'

  const toTop = () => window.scrollTo(0, 0)
</script>

<template>
  <AppSidebar />
  <main class="app-main">
    <div class="app-page">
      <RouterView v-slot="{ Component, route }">
        <Transition name="page" mode="out-in" @before-enter="toTop">
          <component :is="Component" :key="String(route.name)" />
        </Transition>
      </RouterView>
    </div>
  </main>
</template>

<style>
  .app-main {
    margin-left: var(--sidebar-w);
    min-width: 0;
    min-height: 100vh;
    padding: var(--s-7) var(--s-8) var(--s-9);
    background: var(--canvas);
  }
  .app-page {
    max-width: 1760px;
    min-width: 0;
  }
  /* Keeps page blocks from shrinking below their min-content width. */
  :where(.app-page) :where(div, section, article, figure, header, dl) {
    min-width: 0;
  }
  @media (max-width: 1199px) {
    .app-main {
      padding: var(--s-6) var(--s-6) var(--s-8);
    }
  }
  @media (max-width: 899px) {
    .app-main {
      padding: calc(var(--topbar-h) + var(--s-5)) var(--s-4) var(--s-8);
    }
  }
</style>
