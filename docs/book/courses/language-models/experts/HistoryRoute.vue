<script setup>
import {computed,ref} from 'vue'
import q from '../../../../../examples/language-models/experts/results/q-positions.json'
import n from '../../../../../examples/language-models/experts/results/n-positions.json'
import './figures.css'

const model = ref('q'), pos = ref(7)
const data = computed(() => model.value === 'q' ? q : n)
const tokens = ['The','capital','of','地名','is','the','city','of']
const fields = [['conv','卷积输出'],['state','递推状态'],['router','路由输入'],['weights','混合系数']]
const visible = i => i <= pos.value && i > pos.value - 4
const fmt = x => x === 0 ? '0' : x.toFixed(4)
const active = computed(() => tokens.slice(Math.max(0,pos.value-3),pos.value+1).join(' '))
</script>

<template>
  <figure class="exp-figure transfer">
    <strong>地名变化怎样传到路由器</strong>
    <div class="controls">
      <button v-for="[key,title] in [['q','Qwen3.6'],['n','Nemotron']]" :key="key"
        :aria-pressed="key===model" @click="model=key">{{title}}</button>
    </div>
    <div class="cols">
      <button v-for="(token,i) in tokens" :key="i" :class="{window:visible(i)}"
        :aria-pressed="i===pos" :aria-label="'位置 '+i+' '+token"
        @click="pos=i">{{i}}<span><br>{{token}}</span></button>
    </div>
    <label class="range">当前位置 {{pos}}　卷积窗口内的词为 {{active}}
      <input v-model.number="pos" type="range" min="0" max="7"
        aria-label="比较位置" :aria-valuetext="pos+' '+tokens[pos]">
    </label>
    <div class="readout">{{pos<3?'地名尚未出现':pos<7?'地名仍在卷积窗口内':'卷积相同，递推状态仍有差异'}}</div>
    <div v-for="[field,label] in fields" :key="field" class="metric">
      <div class="caption"><span>{{label}}距离</span><b>{{fmt(data[field][pos])}}</b></div>
      <div class="cols" aria-hidden="true">
        <div v-for="(x,i) in data[field]" :key="i" class="bar" :class="{selected:i===pos}">
          <div :style="{height:100*x/Math.max(...data[field])+'%'}"></div>
        </div>
      </div>
    </div>
    <div class="summary">共同入选的专家数</div>
    <div class="cols">
      <span v-for="(count,i) in data.common" :key="i" class="tile" :class="{on:i===pos}">{{count}}</span>
    </div>
    <div aria-live="polite">位置 {{pos}} 各选 {{data.k}} 位，其中 {{data.common[pos]}} 位相同。</div>
    <figcaption>选择位置或移动滑块。浅色标出窗口，开头缺少的位置补零。每组柱子从左至右对应 0–7，分别按本组最大距离缩放，右上角给出当前位置的实际距离。</figcaption>
  </figure>
</template>

<style scoped>
.cols{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:3px;text-align:center}
.cols button{padding:.24rem 0;font-size:.81rem;line-height:1.35;overflow-wrap:anywhere}
.cols button.window:not([aria-pressed=true]){background:var(--vp-c-brand-soft);border-bottom-color:var(--vp-c-brand-1)}
.caption{display:flex;justify-content:space-between;margin-top:.35rem}
.caption b{color:var(--vp-c-brand-1)}
.bar{height:30px;display:flex;align-items:flex-end;background:var(--vp-c-bg);border-radius:4px;overflow:hidden}
.bar div{width:100%;background:var(--vp-c-text-3)}
.bar.selected{outline:1px solid var(--vp-c-brand-1)}
.bar.selected div{background:var(--vp-c-brand-1)}
@media(max-width:540px){
 .cols button span{display:none}
 .cols button{min-height:33px}
 .cols{gap:2px}
}
</style>
