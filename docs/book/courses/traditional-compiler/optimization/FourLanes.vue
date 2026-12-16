<script setup>
import { ref, computed } from 'vue'
const n = ref(4)
const offset = ref(1)
const lengths = [0, 1, 4, 5]
const offsets = [[5, '分离'], [0, '同址'], [1, '右移一格'], [-1, '左移一格']]
const model = computed(() => {
  const x = offset.value < 0 ? 1 : 0
  const y = x + offset.value
  const length = n.value
  const initial = [10,20,30,40,50,60,70,80,90,100]
  const sequential = initial.slice(), batched = initial.slice()
  const stop = length - length % 4
  for (let i=0; i<length; i++) sequential[y+i] = sequential[x+i]+1
  for (let i=0; i<stop; i+=4) {
    const tmp = batched.slice(x+i, x+i+4)
    for (let j=0; j<4; j++) batched[y+i+j] = tmp[j]+1
  }
  for (let i=stop; i<length; i++) batched[y+i] = batched[x+i]+1
  const clash = Math.abs(x-y) < length
  const route = !length ? '直接结束' : !stop ? '长度不足，从 0 开始逐项算' :
    clash ? '两段相交，从 0 开始逐项算' : '四项成组' + (stop===length ? '，无需收尾' : '，再单独算下标 4')
  const mismatch = sequential.findIndex((v,i) => batched[i]!==v)
  return {x,y,route,mismatch,rows:[['初值',initial],['逐项',sequential],['强行成组',batched]]}
})
</script>
<template>
  <figure class="lanes" aria-label="比较逐项计算与四路成组">
    <div class="opts"><strong>长度 n</strong><button v-for="v in lengths" :key="v" :aria-pressed="n===v" @click="n=v">{{ v }}</button></div>
    <div class="opts"><strong>输出 y</strong><button v-for="[d,s] in offsets" :key="d" :aria-pressed="offset===d" @click="offset=d">{{ s }}</button></div>
    <div class="grid" aria-live="polite">
      <div v-for="start in [0,5]" :key="start" class="chunk">
        <div class="row"><b>格号</b><span v-for="j in 5" :key="j">{{ start+j-1 }}</span></div>
        <div v-for="[s,base] in [['读 x',model.x],['写 y',model.y]]" :key="s" class="row">
          <b>{{ s }}</b>
          <span v-for="i in 5" :key="i" :class="{hit: start+i-1>=base && start+i-1<base+n}">
            {{ start+i-1>=base && start+i-1<base+n ? start+i-1-base : '·' }}
          </span>
        </div>
        <div v-for="[label,row] in model.rows" :key="label" class="row">
          <b>{{ label }}</b>
          <span v-for="j in 5" :key="j" :class="{diff:label==='强行成组' && row[start+j-1]!==model.rows[1][1][start+j-1]}">{{ row[start+j-1] }}</span>
        </div>
      </div>
    </div>
    <figcaption aria-live="polite">
      <strong>{{ model.route }}</strong>
      <div>{{ model.mismatch>=0 ? '强行成组时，格 '+model.mismatch+' 最先出现不同的结果。' : n<4 ? '没有完整的一组，两条路径都只会逐项算。' : '这组输入的两份结果相同。' }}</div>
    </figcaption>
  </figure>
</template>
<style scoped>
.lanes{border:1px solid var(--vp-c-divider);border-radius:14px;padding:14px;margin:1.5rem 0;font-size:14px;line-height:1.6}
.opts{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:9px}
.opts strong{min-width:3.4em}
button{color:var(--vp-c-text-2);padding:4px 9px;min-width:34px;border-radius:6px;border:1px solid var(--vp-c-divider);font-weight:600}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
button[aria-pressed=true],.hit{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);font-weight:600}
button[aria-pressed=true]{border-color:currentColor}
.grid{display:grid;gap:15px;margin:16px 0}
.row{display:grid;grid-template-columns:4.4em repeat(5,minmax(0,1fr));gap:3px;margin:3px 0;font-size:13px;align-items:center}
.row span{font:13px/2 var(--vp-font-family-mono);text-align:center;border-radius:4px}
.row:first-child,.row:nth-child(4){color:var(--vp-c-text-2);background:var(--vp-c-bg-soft);border-radius:4px}
.diff{font-weight:700!important;color:var(--vp-c-danger-1);background:var(--vp-c-danger-soft);text-decoration:underline}
figcaption{border-top:1px solid var(--vp-c-divider);padding-top:10px}
@media(min-width:700px){.grid{grid-template-columns:repeat(2,1fr)}}
</style>
