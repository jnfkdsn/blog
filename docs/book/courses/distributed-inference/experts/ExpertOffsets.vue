<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["接收行","展开 · 不填充","展开 · 对齐 4","按段补齐计数"]
const blocks=computed(()=>[
 [['来自秩 0','AB'],['来自秩 1','CD']],
 [['专家 4','ABC'],['专家 5','BD']],
 [['专家 4','ABC·'],['专家 5','BD··']],
 [['专家 4','ABC·'],['专家 5','BD··']]
][pick.value])
</script>

<template>
  <figure class="di cp ep" data-demo="ExpertOffsets">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">横向按物理槽并排，每格上方标出下标</div>
    <div v-for="([name,ids],i) of blocks" :key="name" class="state">
      {{name}}
      <div class="cells" style="--n:4">
        <span v-for="(ch,j) of [...ids]" :key="j" :class="{on:ch==='B',mark:ch==='·'}">
          {{j+(i?blocks[0][1].length:0)}}<br>{{ch==='·'?'填充':ch}}
        </span>
      </div>
    </div>
    <div class="readout" aria-live="polite">{{['共 4 行，按来源的前缀为 2、4、4。','有效结束 3、5。','有效结束 3、6。第二段从 4 开始。','对齐前缀 4、8。最后两槽仍是填充。'][pick]}}</div>
    <figcaption>最后两幅共用同一个示意布局，只改变观察的计数。未展开模式也可以给出按段补齐计数，无需物化这份展开数组。</figcaption>
  </figure>
</template>
