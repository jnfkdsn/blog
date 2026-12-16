<script setup>
import { computed, ref } from 'vue'
const source = ref('下雨天')
const reversed = ref(false)
const tokens = ['下','雨','雪','了','大','天','止','始','雨天','下雨']
const rows = computed(() => {
  let parts = Array.from(source.value)
  const result = [{ label:'拆开', parts }]
  for (const pair of (reversed.value ? ['下雨','雨天'] : ['雨天','下雨'])) {
    const next = []
    for (let i=0; i<parts.length; i++) {
      if(parts[i]===pair[0] && parts[i+1]===pair[1]) {
        next.push(pair)
        i++
      } else next.push(parts[i])
    }
    const hit = next.length < parts.length
    parts=next
    result.push({ label:pair[0]+' + '+pair[1], parts, mark:hit ? pair : '' })
  }
  return result
})
const ids = computed(() => rows.value[2].parts.map(s=>tokens.indexOf(s)).join(', '))
</script>

<template>
  <figure class="merges">
    <div class="samples">
      <button type="button" v-for="s in ['下雨','下雨天','下雨天雨天']" :key="s"
              :aria-pressed="source===s" @click="source=s">{{s}}</button>
    </div>
    <label><input type="checkbox" v-model="reversed"> 交换两条规则的优先级</label>
    <div aria-live="polite">
      <div class="line" v-for="row in rows" :key="row.label">
        <span>{{row.label}}</span>
        <b v-for="(s,i) in row.parts" :key="i" :class="{hit:row.mark===s}">{{s}}</b>
        <small v-if="row.mark===''">无匹配</small>
      </div>
      <strong>编号　[{{ids}}]</strong>
    </div>
    <figcaption>每个框占一个 token，粗边框标出本轮合并。试着保留词表和输入，只交换两条规则。</figcaption>
  </figure>
</template>

<style scoped>
.merges{margin:1.6em 0;padding:clamp(.6rem,3vw,1.2rem);background:var(--vp-c-bg-soft);border-radius:12px;font-size:15px;color:var(--vp-c-text-1)}
.samples,.line{display:flex;align-items:center;flex-wrap:wrap;gap:5px}
button,.line b{border:1px solid var(--vp-c-divider);border-radius:6px;background:var(--vp-c-bg);padding:.3rem .52rem;font-weight:500}
button[aria-pressed=true]{background:var(--vp-c-brand-3);color:var(--vp-c-white,#fff)}
label{display:flex;cursor:pointer;gap:8px;align-items:center;margin:10px 0;min-height:32px}
input{appearance:auto;accent-color:var(--vp-c-brand-1);width:17px;height:17px}
.line{font-variant-numeric:tabular-nums;margin:6px 0}
.line span{width:4.2em}
.line b{padding:.05rem .35rem}
.line .hit{color:var(--vp-c-brand-1);box-shadow:inset 0 0 0 2px currentColor}
strong{display:block;margin-top:.8rem}
figcaption,small{color:var(--vp-c-text-2);font-size:13px;line-height:1.65}
@media(max-width:430px){.merges{font-size:14px}.line b{padding:.04rem .24rem}.line span{width:3.6em}.samples button{padding:.25rem .35rem}}
</style>
