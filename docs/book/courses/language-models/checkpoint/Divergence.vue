<script setup>
import {ref,computed} from 'vue'
const rows=[
 ['转置 Q',1,7.47642,.64793,6,'方阵转置后宽度没变。先看线性层输出，旋转之前查询就对不上。'],
 ['漏掉 K 偏置',1,130,.94464,6,'先比较键的原始投影。第一个位置只有一列可读，光看第一行的读取结果还发现不了。'],
 ['相邻配对',2,35.78662,1.8716,6,'投影相同。位置零的旋转又是恒等变换，至少还要看后续位置。'],
 ['交错分组',3,.15268,16.85227,0,'查询和紧凑键值都能对上。选错组就可能算错分数，记录里最早看见差异的是各头拼起来的读取结果。']
]
const selection=ref(2)
const ex=computed(()=>rows[selection.value])
</script>
<template>
<figure class="lm-fig divergence">
  <div class="choices">
    <button v-for="(r,i) in rows" :key="i" :aria-pressed="i===selection" @click="selection=i">{{r[0]}}</button>
  </div>
  <div class="band" aria-live="polite">
    <div class="stages">
      <div v-for="(s,i) in ['嵌入','QKV','旋转','读取','块输出']" :key="s" :class="{ok:i<ex[1],hit:i===ex[1]}">
        {{s}}<br>{{i<ex[1]?'相符':i===ex[1]?'有差异':'后续'}}
      </div>
    </div>
    <div class="answer">这里最大差 {{ex[2]}}，词表最大差 {{ex[3]}}</div>
    <div>最高项一致 {{ex[4]}} / 6 行</div>
    <div class="explain">{{ex[5]}}</div>
  </div>
  <figcaption>每次只改第一层的一处。图中先比较六个位置，再取该处张量的最大绝对差。不同张量的数值尺度不同。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.stages{display:grid;grid-template-columns:repeat(5,1fr);text-align:center;gap:4px}
.stages div{border-radius:6px;border:1px solid var(--edge);padding:6px 0;color:var(--quiet);line-height:1.65;font-size:clamp(11px,3.25vw,14px)}
.stages .ok{color:var(--teal);background:var(--faint)}
.stages .hit{color:var(--amber);border-color:currentColor;font-weight:600}
.explain{border-top:1px solid var(--edge);padding-top:8px;margin-top:8px}
</style>
