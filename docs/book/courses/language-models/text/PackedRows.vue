<script setup>
import { computed, ref } from 'vue'
const isolate = ref(false)
const ignore = ref(false)
const start = ref(false)
const independent = ['始下雨止','始大雨天止'].flatMap(s =>
  Array.from(s).slice(1).map((target,i) => [s.slice(0,i+1),target]))
const data = computed(() => {
  const inputs = Array.from('始下雨止'+(start.value?'始':'')+'大雨天止')
  const rows = inputs.map((token,i) => ({
    i,token, right:i>=4,
    target: (i===3 && (start.value || ignore.value)) ? null : inputs[i+1] ?? null,
    sees: inputs.map((_,j) => j<=i && (!isolate.value || (i>=4)===(j>=4)))
  }))
  const aligned = rows.filter(row => {
    const prefix = inputs.filter((_,j) => row.sees[j]).join('')
    return independent.some(([text,y])=>text===prefix && y===row.target)
  }).length
  return {inputs, rows, aligned, count:rows.filter(r=>r.target).length}
})
function reset(){isolate.value=false;ignore.value=false;start.value=false}
</script>

<template>
  <figure class="packing">
    <div class="options">
      <label><input type="checkbox" v-model="isolate"> B 只能读本段</label>
      <label><input type="checkbox" :checked="ignore || start" :disabled="start" @change="ignore=!ignore"> 忽略跨界目标</label>
      <label><input type="checkbox" v-model="start"> 给 B 独立起点（同时忽略跨界目标）</label>
    </div>
    <div class="grid" :style="{'--n':data.inputs.length}" aria-hidden="true">
      <div class="line head">
        <span>输入</span>
        <b v-for="(s,j) in data.inputs" :key="j" :class="{boundary:j===4}">{{s}}</b>
        <span>目标</span>
      </div>
      <div class="line" v-for="row in data.rows" :key="row.i" :class="{cut:row.i===4}">
        <span>{{row.i}} {{row.token}}</span>
        <i v-for="(on,j) in row.sees" :key="j" :class="{on,cross:row.right && j<4,boundary:j===4}">
          {{on ? '●' : (row.right && j<4 ? '×' : '')}}
        </i>
        <strong :class="{warn:row.i===3 && row.target}">{{row.target || '—'}}</strong>
      </div>
    </div>
    <div class="legend">● 可读　× 跨段遮挡　— 不计分</div>
    <div aria-live="polite">
      <div class="status"><b>共 {{data.count}} 个目标</b><button type="button" @click="reset">复原</button></div>
      <div>与单独运行的前缀、目标都相同　<b>{{data.aligned}} / 7</b></div>
      <div>{{start ? 'B 的「始」预测「大」。' : (ignore ? '没有一行预测「大」。' : 'A 的「止」预测「大」。')}}{{isolate ? 'B 看不到 A。' : 'B 仍能读到 A。'}}</div>
      <span class="sr" v-for="r in data.rows" :key="r.i">第 {{r.i}} 行 {{r.token}} 能读到 {{data.inputs.filter((_,j)=>r.sees[j]).join(' ')}}，{{r.target ? '预测'+r.target : '不计分'}}。</span>
    </div>
    <figcaption>粗线分开 A、B。图中仅比较读到的 token 和目标，位置编号与每题权重还需另查。</figcaption>
  </figure>
</template>

<style scoped>
.packing{margin:1.5em 0;padding:clamp(.6rem,3vw,1.25rem);border-radius:12px;background:var(--vp-c-bg-soft);font-size:15px;color:var(--vp-c-text-1);line-height:1.65}
.options{display:flex;flex-wrap:wrap;column-gap:1rem}
label,.status{display:flex;align-items:center;gap:8px;min-height:36px}
label{cursor:pointer}
input{appearance:auto;width:17px;height:17px;flex:none;accent-color:var(--vp-c-brand-1)}
.grid{max-width:460px;margin:14px auto 6px}
.line{display:grid;grid-template-columns:2.8em repeat(var(--n),minmax(0,1fr)) 2.8em;text-align:center;align-items:stretch;font-size:14px;line-height:2.1}
.head{color:var(--vp-c-text-2)}
.line i{display:grid;place-items:center;font-style:normal;background:var(--vp-c-bg);font-size:12px;color:var(--vp-c-text-3)}
.line .on{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.line .on.cross,.warn{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1)}
.boundary{border-left:2px solid var(--vp-c-text-2)}
.cut{border-top:2px solid var(--vp-c-text-2)}
figcaption,.legend{color:var(--vp-c-text-2);font-size:13px}
.legend{text-align:center}
.status{justify-content:space-between;margin:9px 0 2px}
button{border:1px solid var(--vp-c-divider);border-radius:6px;padding:.22em .8em;background:var(--vp-c-bg)}
figcaption{margin-top:.7em}
.sr{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden}
@media(max-width:430px){.line{font-size:13px;grid-template-columns:2.4em repeat(var(--n),minmax(0,1fr)) 2.4em}.packing{font-size:14px}.options{column-gap:.7em}}
</style>
