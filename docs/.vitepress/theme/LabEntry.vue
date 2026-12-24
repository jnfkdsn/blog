<script setup lang="ts">
import { ref, computed } from 'vue'
import { withBase } from 'vitepress'
import labs from '../../../scripts/labs.json'
import releases from '../../../examples/environments/releases.json'

const props = defineProps<{ name: keyof typeof labs }>()
const lab = computed(() => labs[props.name])
const environment = computed(() => {
  const key = releases.labs[props.name][0] as keyof typeof releases.profiles
  return releases.profiles[key].label
})
const entries = computed(() => {
  const item = lab.value
  const first = {
    title: 'entryTitle' in item ? item.entryTitle : '',
    folder: item.include[0], command: item.command, expect: item.expect,
  }
  const others = 'additionalEntries' in item ? item.additionalEntries : []
  return [first, ...others].map(entry => {
    const folder = 'examples/' + entry.folder
    // Wrap the directory together with cd. Keep flags like --run intact.
    const tokens = ['cd ' + folder, '\n', ...entry.command.split(/(\s+)/)]
    return { ...entry, commands: tokens.join(''), tokens,
      source: 'https://github.com/jnfkdsn/blog/tree/main/' + folder }
  })
})
const feedback = ref<Record<string, string>>({})
async function copy(folder: string, commands: string) {
  try {
    await navigator.clipboard.writeText(commands)
    feedback.value[folder] = '已复制'
  } catch {
    feedback.value[folder] = '请手动选择命令'
  }
  window.setTimeout(() => { delete feedback.value[folder] }, 2500)
}
</script>

<template>
  <section class="lab-entry" :aria-label="lab.title + '实验包'">
    <div class="lab-row">
      <span class="lab-env">{{ environment }}</span>
      <a v-if="entries.length === 1" :href="entries[0].source" target="_blank" rel="noreferrer">源码与手册</a>
      <a class="lab-zip" :href="withBase('/examples/labs/' + name + '.zip')" download
         :aria-label="'下载' + lab.title + '实验包 ZIP'">下载 ZIP</a>
    </div>
    <div v-for="entry in entries" :key="entry.folder" class="lab-unit">
      <div v-if="entries.length > 1" class="lab-row">
        <strong>{{ entry.title }}</strong>
        <a :href="entry.source" :aria-label="entry.title + '源码与手册'" target="_blank" rel="noreferrer">源码与手册</a>
      </div>
      <div class="lab-shell">
        <button type="button" aria-live="polite" @click="copy(entry.folder, entry.commands)">{{ feedback[entry.folder] || '复制命令' }}</button>
        <code><template v-for="(part, i) in entry.tokens" :key="i"><span v-if="i % 2 === 0">{{ part }}</span><template v-else>{{ part }}</template></template></code>
      </div>
      <div class="lab-expect">{{ entry.expect }}</div>
    </div>
  </section>
</template>

<style scoped>
.lab-entry {
  border-radius: 12px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  overflow: hidden;
  margin-block: 16px 24px;
  font-size: 14px;
}
.lab-row { display: flex; align-items: center; flex-wrap: wrap; gap: 10px 15px; padding: 12px 16px; }
.lab-unit .lab-row { justify-content: space-between; border-top: 1px solid var(--vp-c-divider); }
.lab-env { flex: 1 1 190px; color: var(--vp-c-text-2); line-height: 1.6; font-weight: 500; }
.lab-row a { white-space: nowrap; text-decoration: none; }
.lab-row a:hover { text-decoration: underline; }
.lab-row a.lab-zip {
  background: var(--action-bg);
  color: var(--action-ink);
  padding: 6px 12px;
  border-radius: 7px;
  font-weight: 600;
}
.lab-row a.lab-zip:hover { background: var(--action-hover); text-decoration: none; }
.lab-shell { background: var(--vp-c-bg-soft); padding: 12px 16px; }
.lab-shell code {
  display: block;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 13px;
  padding: 0;
  line-height: 1.9;
  color: var(--vp-c-text-1);
  background: none;
}
.lab-shell code span { display: inline-block; max-width: 100%; vertical-align: top; }
.lab-shell button { float: right; margin: 0 0 0 12px; color: var(--vp-c-brand-1); font-size: 13px; }
.lab-shell button:hover { text-decoration: underline; }
.lab-expect { padding: 12px 16px; line-height: 1.8; }
@media (max-width: 600px) {
  .lab-env { flex-basis: 100%; }
  .lab-row a.lab-zip { margin-left: auto; }
  .lab-shell { display: flex; flex-direction: column; }
  .lab-shell code { font-size: 12px; }
  .lab-shell code span:first-child { padding-left: 1.8em; text-indent: -1.8em; }
  .lab-shell button { align-self: flex-end; margin-bottom: 4px; }
}
</style>
