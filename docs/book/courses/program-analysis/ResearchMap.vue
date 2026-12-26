<script setup lang="ts">
import {ref} from "vue"
import StudyFigure from "./StudyFigure.vue"

const tracks=[
  {name:"控制流合流",start:"34",example:"MLIR 与 Triton",route:"34.4–34.7 → 35.7 → 36.6",
   change:"把两条路径合成一个值，或把四项改成两项一组。",
   result:"切片的起点和长度可能被错误配对，组首 18 却真实存在。前者值得保留配对关系，后者要重新检查访存条件。"},
  {name:"内存与调用",start:"35",example:"循环 gather",route:"35.1–35.6 → 36.4",
   change:"让被调函数从写第 0 项改为写第 2 项，重新编译同一个调用者。",
   result:"对比保留的读取、仍可删除的检查和实际执行次数。若复用旧结论会读错值，就能定位分析失效的后果。"},
  {name:"传递函数",start:"33",example:"已知位乘法",route:"33.6–33.8 → 36.2–36.4",
   change:"固定乘法规则，把直接检查上界改成先加一再检查。",
   result:"两次都多删了 168 个检查，受益的程序却不完全相同。再换成最佳已知位，才能区分规则和表示各自的限制。"}
]
const selected=ref(0)
</script>
<template>
  <StudyFigure label="三组实验怎样支持同一个优化判断">
    <div class="question">一项更精确的事实，能让编译器做出什么改变？</div>
    <div class="tracks" role="group" aria-label="选择实验">
      <button v-for="(item,i) in tracks" :key="item.name" :aria-pressed="i===selected" @click="selected=i">
        <span>第 {{item.start}} 章</span>
        <b>{{item.name}}</b>
        <span>{{item.example}}</span>
      </button>
    </div>
    <div class="connector" aria-hidden="true">↓</div>
    <div class="sheet" aria-live="polite">
      <div class="value">{{tracks[selected].route}}</div>
      <div>{{tracks[selected].change}}</div>
      <div class="answer">{{tracks[selected].result}}</div>
    </div>
    <div class="connector" aria-hidden="true">↓</div>
    <div class="end"><b>36.7　独立研究</b>换一类程序，看原来的解释能否预测新的结果。</div>
  </StudyFigure>
</template>
<style scoped>
.question{margin:10px 0 14px}
.tracks{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.tracks button{display:grid;gap:3px;justify-items:center;align-items:center;padding:9px 3px}
.tracks span{font-size:.9em}
.connector{text-align:center;font-weight:600;color:var(--ink)}
.answer{margin-top:8px;padding-top:8px;border-top:1px solid var(--line)}
.end{border-radius:9px;background:var(--wash);padding:10px}
.end b{display:block;color:var(--ink)}
@media(max-width:630px){
  .tracks{grid-template-columns:1fr;gap:6px}
  .tracks button{grid-template-columns:4.4em 1fr;text-align:left;padding:7px}
  .tracks span:first-child{grid-row:1/3}
  .tracks span:last-child,.tracks b{justify-self:start}
}
</style>
