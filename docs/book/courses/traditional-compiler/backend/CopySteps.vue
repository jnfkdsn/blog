<script setup>
import { ref, computed } from 'vue'
const plans = [
  ['先写 X', [['X','Y'],['Y','X']]],
  ['先写 Y', [['Y','X'],['X','Y']]],
  ['先存旧 X', [['tmp','X'],['X','Y'],['Y','tmp']]]
]
const index = ref(2)
const rows = computed(() => {
  const state = {X:31,Y:12,tmp:'·'}
  const all = [{name:'起始',...state}]
  for(const [dst,src] of plans[index.value][1]) {
    state[dst] = state[src]
    all.push({name:dst+' ← '+src,changed:dst,...state})
  }
  return all
})
const answer = computed(() => {
  const {X,Y} = rows.value[rows.value.length-1]
  return X-Y
})
</script>
<template>
  <figure class="moves" aria-label="同一轮交换的三种执行次序">
    <div class="options"><button v-for="([s],n) in plans" :key="n" :aria-pressed="index===n" @click="index=n">{{s}}</button></div>
    <div aria-live="polite">
      <div class="row"><b>操作</b><b>X</b><b>Y</b><b>tmp</b></div>
      <div v-for="row in rows" :key="row.name" class="row">
        <span>{{row.name}}</span><span v-for="k in ['X','Y','tmp']" :key="k" :class="{changed:k===row.changed}">{{row[k]}}</span>
      </div>
      <figcaption>一次循环后 X − Y = {{answer}}。{{answer===-19?'两份旧值都传到了下一轮。':index===0?'第一步丢了旧 X 的 31。':'第一步丢了旧 Y 的 12。'}}</figcaption>
    </div>
  </figure>
</template>
<style scoped>
.moves{border:1px solid var(--vp-c-divider);border-radius:12px;padding:13px;margin:20px 0;font-size:14px}
.options{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px}
button{border:1px solid var(--vp-c-divider);border-radius:7px;padding:4px 7px}
button[aria-pressed=true],.changed{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);font-weight:700}
.row{display:grid;grid-template-columns:2fr 1fr 1fr 1fr;font:14px/2.25 var(--vp-font-family-mono);text-align:center;border-bottom:1px solid var(--vp-c-divider)}
.row :first-child{text-align:left}
figcaption{margin-top:12px;line-height:1.7}
</style>
