<script setup>
import { computed, ref } from 'vue'
const rows = ref(1)
const share = ref(1)
const count = computed(() => Math.ceil(rows.value / 64))
const blocks = computed(() => count.value * (16 / share.value))
const bytes = computed(() => 4.5 * blocks.value)
const restored = computed(() => 16 * 4096 * (131072 + 320 * rows.value) / 1e9)
const absorbed = computed(() => 16 * rows.value * (131072 + 1088 * 4096) / 1e9)
</script>

<template>
  <figure class="reuse" aria-label="DeepSeek-V2-Lite 一层对旧前缀的计算和读取">
    <figcaption>同一段 4,096 项历史，16 个头</figcaption>
    <div class="setting"><label>本轮查询行数
      <select v-model.number="rows"><option v-for="n in [1,64,128,164,256]" :key="n" :value="n">{{ n }}</option></select>
    </label><label>一组共读的头数
      <select v-model.number="share"><option v-for="n in [1,2,4,8,16]" :key="n" :value="n">{{ n }}</option></select>
    </label></div>
    <div class="heads" aria-hidden="true">
      <div v-for="k in count" :key="k" class="strip">
        <span v-for="j in 16 / share" :key="j" class="piece"><i v-for="h in share" :key="h"/></span>
      </div>
    </div>
    <small>每行代表一块查询，至多 64 行。每个色框里的头共读一遍潜向量和位置键。</small>
    <div aria-live="polite" class="text">
      <strong>{{ count }} 块 × {{ 16 / share }} 组 × 4.5 MiB = {{ bytes }} MiB</strong>
      <div>直接读取潜向量的累计请求量。缓存仍只占 4.5 MiB。</div>
      <div class="bar"><b :style="{ width: 100 * restored / Math.max(absorbed,restored) + '%' }"/></div>
      展开一次再复用　{{ restored.toFixed(3) }} 十亿次乘加
      <div class="bar"><b class="second" :style="{ width: 100 * absorbed / Math.max(absorbed,restored) + '%' }"/></div>
      查询投影与潜向量归约　{{ absorbed.toFixed(3) }} 十亿次乘加
    </div>
    <small>横条比较两条路径的乘加次数。头间共享只改变上面的读取量。</small>
  </figure>
</template>

<style scoped>
.reuse{margin:1.5rem 0;padding:16px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg-soft);border-radius:12px;font-size:.9rem;line-height:1.7}
figcaption{font-weight:650}
.setting{display:flex;flex-wrap:wrap;gap:6px 18px;margin:.8rem 0}
label{display:flex;align-items:center;gap:.5rem}
select{appearance:auto;padding:3px 7px;border:1px solid var(--vp-c-divider);border-radius:6px;color:inherit;background:var(--vp-c-bg);font:inherit}
.strip,.piece{display:flex;gap:3px}
.piece{flex:1;border:1px solid #208775;border-radius:4px;padding:2px;min-width:0}
.piece i{height:19px;flex:1;min-width:1px;background:#289d89;border-radius:2px}
.strip{margin:5px 0}
.text{margin-top:.8rem}
.bar{height:9px;margin:12px 0 3px;border-radius:4px;background:var(--vp-c-divider)}
.bar b{display:block;height:100%;border-radius:4px;background:#9780d7}
.bar b.second{background:#289d89}
small{display:block;color:var(--vp-c-text-2);font-size:.82rem;line-height:1.6}
@media(max-width:420px){.reuse{padding:12px}.piece{padding:1px}.strip,.piece{gap:2px}}
</style>
