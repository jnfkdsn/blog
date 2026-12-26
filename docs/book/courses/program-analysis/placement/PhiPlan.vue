<script setup lang="ts">
import {ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const mode=ref(0)
const rows=[
 {label:'原图 mixed',items:[['J','L 或空缺','是','是','否'],['H','U 或 B','否','是','否'],['Z','H 或 W','否','是','否']],
   detail:'补 RJ。H 虽有不用就离开的路径，却无需补算。Z 最终没有读者。'},
 {label:'可绕过使用',items:[['J','L 或空缺','否','否','—'],['Z','J 或 U','否','否','—']],
   detail:'J 可直接去 Z，不能为右路补算。J 撤销后，Z 的第一项也失去来源。'},
 {label:'两个空输入',items:[['J','两侧都空','是','是','是'],['M','J 或 L','是','是','否']],
   detail:'J 等待。M 不能等，在 J → M 上补一次即可。'},
 {label:'向下游传播',items:[['J','空缺或 D','是','是','否'],['M','J 或空缺','是','是','否']],
   detail:'J 提供结果，M 也不能再等。在 CJ、LM 两处补算。'}]
</script>
<template>
<StudyFigure label="从表达式 Φ 的输入判断是否补算">
  <div class="controls"><button v-for="(r,i) in rows" :key="r.label" :aria-pressed="mode===i" @click="mode=i">{{r.label}}</button></div>
  <div class="sheet mono diagram">
    <template v-if="mode===0">L* 或 R → J → U* → H<br>H → B* → N → H<br>H 或 W* → Z</template>
    <template v-if="mode===1">L* 或 R → J<br>J → U* → Z<br>J → Z</template>
    <template v-if="mode===2">C 改写或 D 直达 → J<br>J 或 L* → M → U* → Z</template>
    <template v-if="mode===3">C 改写或 D* → J<br>J 或 L 直达 → M → U* → Z</template>
  </div>
  <div class="row"><b>Φ</b><b>输入</b><b>下安全</b><b>许可</b><b>等待</b></div>
  <div class="row" v-for="record in rows[mode].items" :key="record[0]">
    <span v-for="(v,i) in record" :key="i" :class="{value:i===0 || v==='是'}">{{v}}</span>
  </div>
  <div class="hint">星号表示原始求值。没有许可的点不考虑等待。</div>
  <div aria-live="polite">{{rows[mode].detail}}</div>
</StudyFigure>
</template>
<style scoped>
.row{display:grid;grid-template-columns:.45fr 1.7fr 1fr .8fr .8fr;text-align:center;border-bottom:1px solid var(--line);padding:9px 0}
.diagram{line-height:1.9}
</style>
