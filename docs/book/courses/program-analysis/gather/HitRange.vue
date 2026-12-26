<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {computed,ref} from 'vue'
const base=ref(0),j=ref(2),limit=ref(2),trips=ref(3)
const h=computed(()=>base.value+j.value-1)
const hit=computed(()=>h.value>=0&&h.value<trips.value)
const max=computed(()=>hit.value?Math.max(2,h.value+limit.value):2)
</script>
<template>
  <StudyFigure label="写入同一物理格的轮次与两项优化">
    <div class="controls">
      <span>dst 起点</span>
      <button v-for="s in [0,1,4]" :key="s" :aria-pressed="base===s" @click="base=s">{{s}}</button>
    </div>
    <div class="controls">
      <span>写入</span>
      <button v-for="n in [0,1,2]" :key="n" :aria-pressed="j===n" @click="j=n">dst[{{n}}]</button>
    </div>
    <div class="controls">
      <button :aria-pressed="limit===1" @click="limit=3-limit">偏置至多 1</button>
      <button :aria-pressed="trips===1" @click="trips=4-trips">至多一轮</button>
    </div>
    <div aria-live="polite">
      <div>两视图长 3，偏置 0…{{limit}}，轮数 0…{{trips}}。</div>
      <div class="map">
        <div v-for="i in [0,1,2]" :key="i" class="sheet" :class="{active:i===h&&hit}">
          <b>i = {{i}}</b><br>读第 {{i+1}} 格<br>{{i>=trips?'不进入':i===h?'同格':'不同格'}}
        </div>
      </div>
      <div>写第 {{base+j}} 格。{{hit?'命中时写入 ['+h+', '+(h+limit)+']。':'没有轮次能命中。'}}</div>
      <div>分析给出的重读范围为 [0, {{max}}]。</div>
      <strong class="value">{{hit?'保留重读':'复用旧值'}}，{{max>=3?'保留':'消除'}} data 检查。</strong>
    </div>
  </StudyFigure>
</template>
<style scoped>
.map{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:12px 0}.map .sheet{padding:8px 0;text-align:center}
</style>
