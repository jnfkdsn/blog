<script setup>
import { ref, computed } from 'vue'
const choice = ref(0)
const cases = [
  ['fresh','写 q[0]，q 独立分配','NoModRef','写另一块存储','允许','遇到 Write，保留两次读'],
  ['other_index','写 p[1]','Mod','同一数组，元素分离','允许','遇到 Write，保留两次读'],
  ['quiet','执行 a + a','NoModRef','没有写入','允许','没有阻碍，只剩一次读'],
  ['call','调用 touch(p)','ModRef','可能改变 p[0]','依据不足','效果未知，保留两次读'],
  ['nested','条件成立就写 p[0]','ModRef','可能改变 p[0]','依据不足','内含 Write，保留两次读']
]
const row = computed(() => cases[choice.value])
</script>

<template>
  <section class="bench">
    <div class="bar"><button v-for="(v,i) in cases" :key="v[0]" :aria-pressed="choice===i" @click="choice=i">{{v[0]}}</button></div>
    <div class="flow"><div>读 p[0]</div><span>→</span><div><b>{{row[1]}}</b></div><span>→</span><div>再读 p[0]</div></div>
    <div class="result" aria-live="polite">
      对 p 的查询　<span class="mono">{{row[2]}}</span><br>
      能否复用　{{row[3]}}，{{row[4]}}<br>
      20.1.8 的 CSE　<b>{{row[5]}}</b>
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

.bench {container-type:inline-size}
@container (max-width: 32rem) {
  .bench .flow {flex-direction:column;align-items:stretch;gap:.15rem}
  .bench .flow > div {flex:auto}
  .flow > span {align-self:center;transform:rotate(90deg)}
}
</style>
