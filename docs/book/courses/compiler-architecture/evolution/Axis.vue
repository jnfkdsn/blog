<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const l=ref(2), d=ref(2)
</script>
<template>
 <Diagram title="固定 axis = 1，观察与第一项共用分母的坐标">
  <div class="switches">L
    <button v-for="n in [1,2,3]" :key="n" :aria-pressed="l===n" @click="l=n">{{n}}</button>
  </div>
  <div class="switches">D
    <button v-for="n in [1,2,3]" :key="n" :aria-pressed="d===n" @click="d=n">{{n}}</button>
  </div>
  <div class="boxes">
    <div v-for="v in [11,13]" :key="v">
      <strong>版本 {{v}}</strong>
      <div class="boxes" :style="{'--cols': d}">
        <span v-for="t in l*d" :key="t" class="node mono" :class="{now:v===11||(t-1)%d===0}">{{Math.floor((t-1)/d)}},{{(t-1)%d}}</span>
      </div>
      <span>第一项 1 / {{v===11?l*d:l}}</span>
    </div>
  </div>
  <div class="note" aria-live="polite">格内是 (l,d)，输入全为 0。{{d===1?'每行只有一列，两种分组相同。':'左侧遍历整个平面，右侧只读第一列。'}}</div>
 </Diagram>
</template>
