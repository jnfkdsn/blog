<script setup>
import { computed, ref } from 'vue'
const tokens = [...'始甲乙甲乙乙甲甲止']
const stride = ref(2)
const target = ref(5)
const windows = computed(() => {
  const rows = []
  for (let end=4; end<=8; end+=stride.value) {
    const start=end-4, first=end===4?1:end-stride.value+1
    rows.push({start,end,first})
  }
  return rows
})
const selected = computed(()=>windows.value.find(r=>target.value>=r.first && target.value<=r.end))
const context = computed(()=>tokens.slice(selected.value.start,target.value).join(''))
</script>
<template>
  <figure class="lm-fig window-score">
    <div class="choices">步长
      <button v-for="s in [1,2,4]" :key="s" type="button" :aria-pressed="stride===s" @click="stride=s">{{s}}</button>
    </div>
    <div class="strip">
      <span v-for="(x,i) in tokens" :key="i">{{i}}<b>{{x}}</b></span>
    </div>
    <div v-for="r in windows" :key="r.end" class="strip row">
      <span v-for="(x,i) in tokens" :key="i"
        :class="{past:r===selected && i>=r.start && i<target,
                 scored:i>=r.first && i<=r.end, active:r===selected && i===target,
                 input:i>=r.start && i<r.end}">
        {{i>=r.start && i<=r.end ? x : '·'}}
      </span>
    </div>
    <label>目标位置 {{target}}<input type="range" min="1" max="8" step="1" v-model.number="target"></label>
    <div class="band" aria-live="polite">用位置 {{target-1}} 的输出预测第 {{target}} 格「{{tokens[target]}}」。这一行能读到「{{context}}」，共 {{context.length}} 项。</div>
    <figcaption>每行一次调用。下划线标出四个输入，圆点标出本次计分的目标。选中目标有外框，底色是它实际用到的历史。一个符号也可以同时是前一行预测的目标和后一行的输入。</figcaption>
  </figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.strip{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:2px;text-align:center;font-size:13px;color:var(--quiet)}
.strip b{display:block;font-size:15px;color:var(--ink)}
.row{margin:.55em 0 1.05em;font-size:15px}
.row span{position:relative;padding:3px 0;border-bottom:2px solid transparent}
.row .input{border-color:var(--blue);color:var(--ink)}
.row .scored::after{content:'';position:absolute;bottom:-10px;left:calc(50% - 3px);width:6px;height:6px;border-radius:50%;background:var(--teal)}
.row .past{background:var(--wash);color:var(--blue)}
.row .active{outline:2px solid var(--teal);font-weight:bold;color:var(--teal);border-radius:4px;outline-offset:-1px}
label{margin-bottom:.5em}
</style>
