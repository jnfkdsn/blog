<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {ref} from 'vue'
const size=ref(2)
const a=[0,1,4,5], b=[16,17,18,19]
</script>
<template>
  <StudyFigure label="连续组越短，组首越多">
    <div class="controls">
      <button v-for="n in [2,1]" :key="n" :aria-pressed="n===size" @click="size=n">合流后每组 {{n}} 项</button>
    </div>
    <div aria-live="polite">
      <div v-for="(r,k) in [{v:a,c:2},{v:b,c:4},{v:a,c:size},{v:b,c:size}]" :key="k">
        <div v-if="k%2===0" class="heading">{{k===0?'选择前':'按共同保证分组'}}</div>
        <div class="row">
          <b>{{k%2?'B':'A'}}</b>
          <div v-for="j in 4/r.c" :key="j" class="group">
            <span v-for="(x,i) in r.v.slice((j-1)*r.c,j*r.c)" :key="x"
              :class="{active:i===0,newHead:i===0&&j>1&&(j-1)*r.c%(k%2?4:2)!==0}">
              {{x}}<small v-if="i===0">{{(j-1)*r.c%(k%2?4:2)?'新组首':'组首'}}</small>
            </span>
          </div>
        </div>
      </div>
      <div class="hint">所有组首为 {{[...a,...b].filter((x,j)=>j%size===0).join('、')}}。<br>
        {{size===2?'新增的 18 能被 2 整除，不能被 4 整除。':'每项单独成组，1 也成了组首。'}}</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.heading{margin-top:12px}.row,.group{display:flex;align-items:center;text-align:center}.row{gap:5px;margin:5px 0}.group{flex-grow:1;flex-basis:auto;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:var(--vp-c-bg)}
.group span{width:0;flex:1;min-height:3.4em;display:grid;align-content:center}.group:nth-child(2):last-child{flex:1}.group small{display:block}.group .newHead{color:var(--accent);font-weight:650}
</style>
