<script setup>
import { ref, computed } from 'vue'
const n = ref(4)
const offset = ref(1)
const width = ref(4)
const lengths = [0, 1, 4, 5, 8]
const offsets = [[8, '分离'], [0, '同址'], [1, '右移一格'], [-1, '左移一格'], [4, '右移四格']]
const model = computed(() => {
  const x = offset.value < 0 ? 1 : 0
  const y = x + offset.value
  const length = n.value
  const w = width.value
  const size = Math.max(8, 4*Math.ceil((Math.max(x,y)+length)/4))
  const starts = Array.from({length:size/4}, (_,j) => j*4)
  const initial = Array.from({length:size}, (_,j) => 10*(j+1))
  const sequential = initial.slice(), batched = initial.slice()
  const stop = length - length % w
  for (let i=0; i<length; i++) sequential[y+i] = sequential[x+i]+1
  for (let i=0; i<stop; i+=w) {
    const tmp = batched.slice(x+i, x+i+w)
    for (let j=0; j<w; j++) batched[y+i+j] = tmp[j]+1
  }
  for (let i=stop; i<length; i++) batched[y+i] = batched[x+i]+1
  const clash = Math.abs(x-y) < length
  const route = !length ? '直接结束' : !stop ? '长度不足，从 0 开始逐项算' :
    clash ? '两段相交，从 0 开始逐项算' : (stop/w)+' 组，每组 '+w+' 项' + (stop===length ? '，无需收尾' : '，从下标 '+stop+' 开始逐项算')
  const mismatch = sequential.findIndex((v,i) => batched[i]!==v)
  const reason = !stop ? '没有完整的一组，两种执行都按原顺序逐项计算。' :
    mismatch >= 0 ? '格 '+mismatch+' 最先不同。第 '+(mismatch-y)+' 轮提前读了格 '+(mismatch-y+x)+'。' :
    offset.value===4 && length===8 ? '第二组从格 4 读到第一组写入的 11，给格 8 写入 12。' : '两份结果相同。'
  return {x,y,starts,route,reason,rows:[['初值',initial],['逐项',sequential],['强行成组',batched]]}
})
</script>
<template>
  <figure class="lanes" aria-label="按不同宽度比较逐项计算与分组执行">
    <div class="opts" role="group" aria-label="长度"><strong>长度 n</strong><button v-for="v in lengths" :key="v" :aria-pressed="n===v" @click="n=v">{{ v }}</button></div>
    <div class="opts" role="group" aria-label="分组宽度"><strong>宽度 W</strong><button v-for="w in [4,8]" :key="w" :aria-pressed="width===w" @click="width=w">{{ w }}</button></div>
    <div class="opts" role="group" aria-label="输出偏移"><strong>输出 y</strong><button v-for="[d,s] in offsets" :key="d" :aria-pressed="offset===d" @click="offset=d">{{ s }}</button></div>
    <div class="grid" aria-live="polite">
      <div v-for="start in model.starts" :key="start" class="chunk">
        <div class="row"><b>格号</b><span v-for="j in 4" :key="j">{{ start+j-1 }}</span></div>
        <div v-for="[s,base] in [['读 x',model.x],['写 y',model.y]]" :key="s" class="row">
          <b>{{ s }}</b>
          <span v-for="i in 4" :key="i" :class="{hit: start+i-1>=base && start+i-1<base+n}">
            {{ start+i-1>=base && start+i-1<base+n ? start+i-1-base : '·' }}
          </span>
        </div>
        <div v-for="[label,row] in model.rows" :key="label" class="row">
          <b>{{ label }}</b>
          <span v-for="j in 4" :key="j" :class="{diff:label==='强行成组' && row[start+j-1]!==model.rows[1][1][start+j-1]}">{{ row[start+j-1] }}</span>
        </div>
      </div>
    </div>
    <figcaption aria-live="polite">
      <strong>{{ model.reason }}</strong>
      <div>采用区间检查时，{{ model.route }}。</div>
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
.row{display:grid;grid-template-columns:4.4em repeat(4,minmax(0,1fr));gap:3px;margin:3px 0;font-size:13px;align-items:center}
.row span{font:13px/2 var(--vp-font-family-mono);text-align:center;border-radius:4px}
.row:first-child,.row:nth-child(4){color:var(--vp-c-text-2);background:var(--vp-c-bg-soft);border-radius:4px}
.diff{font-weight:700!important;color:var(--vp-c-danger-1);background:var(--vp-c-danger-soft);text-decoration:underline}
figcaption{border-top:1px solid var(--vp-c-divider);padding-top:10px}
@media(min-width:700px){.grid{grid-template-columns:repeat(2,1fr)}}
</style>
