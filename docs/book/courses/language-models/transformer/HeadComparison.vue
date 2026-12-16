<script setup>
import {ref, computed} from 'vue'
import cases from '../../../../../examples/language-models/transformer/results/questions.json'
const request = ref(1)
const layer = ref(0)
const current = computed(() => cases[request.value])
const heads = computed(() => current.value.weights[layer.value])
const maxima = computed(() => heads.value.map(w => w.indexOf(Math.max(...w))))
const pct = w => w > 0 && 100*w < .01 ? '<0.01' : (100*w).toFixed(2)
</script>
<template>
  <figure class="lm-fig comparison">
    <div class="toggles">
      <div class="choices" role="group" aria-label="切换提问">
        <button v-for="(item, i) in cases" :key="i" type="button" :aria-pressed="request===i" @click="request=i">{{ item.words[7] }}</button>
      </div>
      <div class="choices" role="group" aria-label="切换观察的层">
        <button v-for="(name,i) in ['第一层','第二层']" :key="i" type="button" :aria-pressed="layer===i" @click="layer=i">{{name}}</button>
      </div>
    </div>
    <div class="band">
      <div class="group cols"><span>位置</span><span v-for="h in 3" :key="h">头 {{h-1}}</span></div>
      <div v-for="(word,i) in current.words" :key="i" class="group row" :class="{wanted:i===request}">
        <span class="word">{{i}}　{{word}}</span>
        <span v-for="(head,j) in heads" :key="j" class="amount" :class="{peak:maxima[j]===i}">
          <i :style="{width:(head[i]*100)+'%'}"></i>
          <span>{{pct(head[i])}}</span>
        </span>
      </div>
    </div>
    <figcaption>每列是提问位置的一个头，单位为百分比。描边标出要查的记录，下划线标出每列的最大权重。第二层的行名沿用输入词。</figcaption>
    <div class="answer" aria-live="polite">{{current.words[7]}}，最终预测「{{current.answer}}」　{{(current.confidence*100).toFixed(3)}}%</div>
    <div class="note">切换层只改变观察位置。预测始终取自两层都算完的模型。</div>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.toggles{display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;margin:0 0 12px}
.toggles .choices{margin:0}
.comparison .band{padding:8px}
.group{display:grid;grid-template-columns:1.15fr repeat(3,minmax(0,1fr));text-align:center;align-items:center;gap:5px;padding:4px;font-size:14px}
.cols,.note{color:var(--quiet);font-size:13px}
.word{text-align:left}
.row{border:1px solid transparent;border-radius:6px}
.wanted{border-color:var(--teal)}
.wanted .word{color:var(--teal);font-weight:650}
.amount{position:relative;line-height:1.85;border-radius:4px;background:var(--vp-c-bg-soft)}
.amount i{position:absolute;top:0;left:0;bottom:0;background:var(--blue);opacity:.18;border-radius:4px}
.amount span{position:relative}
.peak span{font-weight:650;text-decoration:underline;text-underline-offset:3px;color:var(--blue)}
@media(max-width:405px){.group{font-size:12px;padding:4px 1px;gap:3px}.comparison .band{padding:4px}.word{white-space:nowrap}}
</style>
