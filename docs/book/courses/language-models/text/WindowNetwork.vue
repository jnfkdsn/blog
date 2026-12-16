<script setup>
import { computed, ref } from 'vue'
import net from '../../../../../examples/language-models/text/results/window-network.json'

const input = ref('下雨')
const noLeft = ref(false)
const translate = ref(false)
const coord = ref(0)
const ids = computed(() => Array.from(input.value, c => net.tokens.indexOf(c)))
const vectors = computed(() => ids.value.map(i => net.E[i]))
const x = computed(() => vectors.value.flat())
const dot = (a, b) => a.reduce((total, v, i) => total + v * b[i], 0)
const layer = computed(() => net.W.map((w, j) => {
  const left = noLeft.value ? 0 : dot(w.slice(0, 4), x.value.slice(0, 4))
  const right = dot(w.slice(4), x.value.slice(4))
  return {left, right, bias: net.b[j], h: Math.tanh(left + right + net.b[j])}
}))
const active = computed(() => layer.value[coord.value])
const output = computed(() => {
  const h = layer.value.map(row => row.h)
  const z = net.U.map((u, j) => dot(u, h) + net.c[j] + (translate.value ? 2 : 0))
  const numerators = z.map(v => Math.exp(v - Math.max(...z)))
  const total = numerators.reduce((a, b) => a + b)
  return z.map((v, i) => ({symbol: net.outputs[i], z: v, p: numerators[i] / total}))
})
const leading = computed(() => output.value.reduce((a, b) => a.p > b.p ? a : b))
const rounded = n => n.toFixed(3).replace('-', '−')
function restore() {
  input.value = '下雨'
  noLeft.value = false
  translate.value = false
  coord.value = 0
}
</script>

<template>
  <figure class="window-net">
    <div class="buttons">
      <button v-for="s in ['下雨','大雨','下雪']" :key="s" type="button" :aria-pressed="input===s" @click="input=s">{{ s }}</button>
      <button class="restore" type="button" @click="restore">复原</button>
    </div>
    <div class="step">两次查表 <small>共用 E · 8 × 4</small></div>
    <div class="lookup">
      <div v-for="(v,i) in vectors" :key="i" class="piece">
        <span>{{ input[i] }}　<small>编号 {{ ids[i] }}</small></span>
        <div class="values"><b v-for="(n,j) in v" :key="j">{{ rounded(n) }}</b></div>
      </div>
    </div>
    <div class="join" aria-hidden="true"></div>
    <div class="concat">从左到右拼接为 8 维输入 x</div>
    <div class="step">隐藏层 <small>W · 12 × 8，偏置与 tanh</small></div>
    <label><input type="checkbox" v-model="noLeft">把 W 的左四列置零</label>
    <div class="activation" aria-label="选择一个隐藏坐标" role="group">
      <button v-for="(r,j) in layer" :key="j" type="button" :aria-pressed="coord===j"
              :aria-label="'坐标 '+(j+1)+'，值 '+rounded(r.h)" @click="coord=j">
        <span class="cell"><i :class="{negative:r.h<0}"
          :style="{ height: (Math.abs(r.h)*49)+'%' }"></i></span>
        {{ j+1 }}
      </button>
    </div>
    <div class="math-row" aria-live="polite">
      <span>左字<b>{{ rounded(active.left) }}</b></span>
      <span>右字<b>{{ rounded(active.right) }}</b></span>
      <span>偏置<b>{{ rounded(active.bias) }}</b></span>
      <span>h 第 {{ coord+1 }} 项<b>{{ rounded(active.h) }}</b></span>
    </div>
    <div class="note">选择一个坐标。前三个数相加，再取 tanh。</div>
    <div class="step">词表投影 <small>U · 7 × 12 与偏置</small></div>
    <label><input type="checkbox" v-model="translate">七个分数都加 2</label>
    <div class="scores">
      <div class="score heading"><span>字</span><span>logit</span><span>softmax</span><span>概率</span></div>
      <div v-for="row in output" :key="row.symbol" :class="['score',{winner:leading.symbol===row.symbol}]">
        <span>{{ row.symbol }}</span><span>{{ rounded(row.z) }}</span>
        <i><em :style="{width: (100*row.p)+'%'}"></em></i>
        <span>{{ row.p < .0000005 ? '\u003c0.000001' : row.p.toFixed(6) }}</span>
      </div>
    </div>
    <div class="summary" aria-live="polite">「{{input}}」之后概率最高的候选为「{{leading.symbol}}」，约占 {{ (100*leading.p).toFixed(2) }}%。</div>
    <figcaption>切换前缀会重新计算，两个开关都不会重新训练网络。图中数值经过舍入，下一层仍用完整数值。</figcaption>
  </figure>
</template>

<style scoped>
.window-net{--ink:var(--vp-c-brand-1);--panel:var(--vp-c-bg);--soft:var(--vp-c-brand-soft);--right:#485f9a;--shade:#e5ecfc;--edge:var(--vp-c-divider);--dim:var(--vp-c-text-2);margin:1.4rem 0;padding:clamp(.65rem,3vw,1.2rem);border:1px solid var(--edge);border-radius:14px;background:var(--vp-c-bg-soft);font-size:15px;line-height:1.6;font-variant-numeric:tabular-nums}
.dark .window-net{--right:#b4caff;--shade:#21395a}
button,label{cursor:pointer}
button:focus-visible,input:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
.buttons,.step,.math-row,label{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.buttons button{padding:5px 11px;border:1px solid var(--edge);border-radius:7px;background:var(--panel);font-weight:550}
.buttons button[aria-pressed=true]{background:var(--soft);color:var(--ink);border-color:currentColor}
.buttons .restore{margin-left:auto;font-size:13px}
.step{justify-content:space-between;margin:1em 0 .38em;font-weight:600}
small,.note,figcaption,.heading{font-size:13px;color:var(--dim);font-weight:400}
.lookup,.values{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.piece{border-top:3px solid currentColor;color:var(--ink);background:var(--soft);padding:6px 3px;text-align:center;border-radius:6px}
.piece:nth-child(2){color:var(--right);background:var(--shade)}
.values{grid-template-columns:repeat(4,minmax(0,1fr));gap:2px;font-size:13px}
.piece b,.math-row b{font-weight:500}
.join{width:50%;height:11px;border:1px solid var(--dim);border-top:0;margin:auto}
.concat{text-align:center;border-bottom:1px solid var(--edge);padding:5px 0 13px}
label{min-height:32px;font-size:14px}
input{appearance:auto;accent-color:var(--ink);width:16px;height:16px}
.activation{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));margin:.4em 0 .8em;gap:2px}
.activation button{border-radius:3px;font-size:12px;background:var(--panel);padding:2px}
.activation button[aria-pressed=true]{box-shadow:0 0 0 1px var(--ink);font-weight:700}
.cell{display:block;position:relative;height:54px;background:linear-gradient(transparent 49%,var(--dim) 49% 51%,transparent 51%)}
.cell i{position:absolute;bottom:50%;left:21%;right:21%;border-radius:2px 2px 0 0;background:var(--ink)}
.cell i.negative{top:50%;bottom:auto;background:var(--right);border-radius:0 0 2px 2px}
.math-row{display:grid;grid-template-columns:repeat(4,1fr);gap:2px;font-size:13px;text-align:center;color:var(--dim)}
.math-row span{background:var(--panel);padding:.4em 0;border-radius:4px}
.math-row b{display:block;color:var(--vp-c-text-1)}
.math-row span:last-child{background:var(--soft);color:var(--ink)}
.note{margin:.5em 0 0;border-bottom:1px solid var(--edge);padding-bottom:.85em}
.scores{background:var(--panel);border-radius:8px;padding:6px 10px;margin-top:6px}
.score{display:grid;grid-template-columns:1.5em 4.8em 1fr 5.6em;gap:10px;line-height:1.92;align-items:center;text-align:right;font-size:14px}
.score span:first-child,.heading span:nth-child(3){text-align:center}
.score i{display:block;height:8px;background:var(--vp-c-bg-soft);border-radius:3px}
.score em{display:block;height:100%;background:var(--ink);border-radius:3px}
.winner,.summary{font-weight:600;color:var(--ink)}
.summary{margin:.75em 0 .35em}
@media(max-width:650px){.values{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:500px){.activation{grid-template-columns:repeat(6,minmax(0,1fr));gap:5px}.cell{height:34px}}
@media(max-width:430px){.window-net{font-size:14px}.score{font-size:13px;gap:5px;grid-template-columns:1.3em 4em 1fr 5.8em}.scores{padding:6px}.buttons button{padding:5px 8px}.lookup{gap:6px}.values,.math-row{font-size:12px}.activation button{padding:1px}}
</style>
