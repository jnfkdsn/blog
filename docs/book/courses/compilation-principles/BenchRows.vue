<script setup>
import {computed,ref} from 'vue'
import Panel from './StorageFigure.vue'
// ns/call in trial order, derived from versions/results/samples.txt
const rows=[
  {name:'2048×17',
   save:[32713.03125,35461.328125,32521.59375,32800.46875,36157.765625,32423.421875,31960.53125,32876.828125,32964.875,31856.828125,33052.921875,32349.59375,32283.046875],
   redo:[19826.15625,19142.28125,18996.359375,19109.546875,19127.109375,19380.046875,19424.140625,19313.328125,19275.21875,19185.109375,19021.015625,19032.390625,18904.671875]},
  {name:'512×256',
   save:[103833.625,103112.75,104275,105344.9375,109447.0625,107072.5625,108965.1875,121507.875,109881.4375,106934.6875,107455.0625,106761.4375,129155.625],
   redo:[110095.8125,104471,111174.625,110917.1875,122801.6875,115131.25,114147.3125,116600.1875,114710.75,116655.3125,115235.5625,115305.75,139075.875]},
  {name:'32×4096',
   save:[102711.1875,103764.9375,102286.3125,100998.5625,99568.5,100075.125,97690.0625,98493.375,98530,99102.4375,96899.5,103322.3125,106623.8125],
   redo:[112322.9375,107566.25,105732.6875,104173.625,104812.4375,107239.25,103328.625,105800.3125,103560.6875,104463.875,100100.4375,101009.9375,100257.9375]},
  {name:'3×17',
   save:[46.00599670410156,45.43562316894531,45.05513000488281,47.430938720703125,47.486358642578125,48.99174499511719,48.00843811035156,49.44911193847656,46.20225524902344,47.10728454589844,46.46769714355469,45.34278869628906,45.22621154785156],
   redo:[27.168930053710938,28.893310546875,28.049072265625,28.716156005859375,29.876876831054688,29.712432861328125,29.593215942382812,28.802474975585938,29.050308227539062,28.353271484375,28.564208984375,28.104202270507812,27.632156372070312]},
  {name:'1001×19',
   save:[11001.25,10841.6328125,11037.2265625,10987.3359375,11061.09375,10830.9609375,10937.53125,10902.1875,11060.78125,11092.25,11027.6484375,11207.125,10939.421875],
   redo:[8028.515625,7902.65625,8587.6328125,7917.7578125,7995.078125,8006.3046875,9978.453125,7960.765625,7940.4453125,8164.3515625,8072.234375,8040.4609375,8017.296875]},
  {name:'128×1025',
   save:[97191.6875,94859.75,97351.6875,96653.4375,92824.4375,97433.9375,98546.4375,93900.875,96600.3125,97823.5,95286.625,112299.6875,95928.625],
   redo:[95063.375,94732,96995,100070.125,117161.5,96201.1875,97949.375,96434.625,94714.3125,115515.1875,95141.8125,97626.1875,101135.8125]},
  {name:'2×65537',
   save:[90945.3125,88398.3125,86686.1875,85941.125,89520.3125,88765.8125,86895.5625,94879.375,132068.4375,90071.875,89648.125,97004.4375,90356.5],
   redo:[90647.4375,90947.875,90259.0625,89890.3125,92627.125,92062.25,92429.125,91967.4375,139850.4375,93974.25,92809.875,95437.1875,94702.25]},
  {name:'2048×4096',
   save:[6448111,6305414,6513120,6680053,6632957,7255538,6968109,7342335,9150109,7723936,7623124,7126421,7379681],
   redo:[7404873,7626535,7867373,7645914,7798599,7985094,9196427,8438950,8407731,8556804,8467144,8433127,8522418]}
]
const picked=ref(0)
const row=computed(()=>rows[picked.value])
// All raw times are integer ns divided by powers of two. Match Python's ties-to-even.
function fmt(n) {
  const scaled = n*10
  const low = Math.floor(scaled)
  const up = scaled-low > 0.5 || (scaled-low === 0.5 && low%2 !== 0)
  return ((low+Number(up))/10).toFixed(1)
}
function stats(xs) {
  const sorted=[...xs].sort((a,b)=>a-b)
  return [sorted[3],sorted[6],sorted[9]]
}
const series=computed(()=>[stats(row.value.save),stats(row.value.redo)])
const max=computed(()=>Math.max(...series.value.flat())*1.04)
const diffs=computed(()=>row.value.save.map((x,i)=>x-row.value.redo[i]))
const wins=computed(()=>diffs.value.filter(d=>d>0).length)
</script>
<template>
  <Panel>
    <div class="controls" v-for="(group,i) in [rows.slice(0,3),rows.slice(3)]" :key="i">
      {{ i?'留出':'校准' }}
      <button v-for="item in group" :key="item.name" :aria-pressed="row.name===item.name" @click="picked=rows.indexOf(item)">{{item.name}}</button>
    </div>
    <div aria-live="polite" class="note">
      <b>{{row.name}}　纳秒 / 次</b>
      <div v-for="([lo,mid,hi],i) in series" :key="i" class="sample">
        <div>{{i?'重算':'保存'}}　<b>{{fmt(mid)}}</b></div>
        <div class="scale">
          <i :style="{width:mid/max*100+'%'}"></i>
          <span :style="{left:lo/max*100+'%',width:(hi-lo)/max*100+'%'}"></span>
        </div>
        <small>中间七个数　{{fmt(lo)}} – {{fmt(hi)}}</small>
      </div>
      <div>逐轮比较，重算用时更短的有 {{wins}} 轮</div>
      <div class="rounds"><span v-for="(d,i) in diffs" :key="i" :class="{selected:d>0}">{{d>0?'重':d<0?'存':'平'}}</span></div>
      <div>先逐轮相减再取中位数，保存减重算为 {{fmt(stats(diffs)[1])}} 纳秒。</div>
    </div>
    <figcaption>两条从零开始，条长表示各自中位数，横线从排序第 4 个数连到第 10 个数。更换形状后会调整刻度。下方按轮次标记用时更短的版本。</figcaption>
  </Panel>
</template>
<style scoped>
.sample{margin:12px 0}
.scale{height:18px;background:var(--paper);border-radius:5px;position:relative}
.scale i{display:block;height:100%;background:var(--accent);opacity:.46;border-radius:5px}
.scale span{position:absolute;min-width:1px;top:4px;height:11px;border-inline:2px solid var(--vp-c-text-1);box-sizing:border-box}
.scale span:after{content:"";position:absolute;top:4px;left:0;right:0;height:2px;background:var(--vp-c-text-1)}
.rounds{display:grid;grid-template-columns:repeat(13,1fr);gap:2px;margin:8px 0}
.rounds span{text-align:center;font-size:12px;border-radius:4px;padding:4px 0;background:var(--paper)}
.rounds .selected{background:var(--soft)}
</style>
