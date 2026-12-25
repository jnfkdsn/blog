<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const width = ref(3)
const check = ref(true)
// Keep only children of surviving parents. These shortlists contain the
// union of the top rows from replays at widths 1 through 4.
const bands = computed(() => {
  const out = []
  let parents = ['']
  for (const ranked of [['2','3','1','4'],['26','25','44','32'],['261','260','263','259']]) {
    parents = ranked.filter(s => parents.includes(s.slice(0,-1))).slice(0,width.value)
    out.push(parents)
  }
  return out
})
const target = ['2','25','259']
const leaves = computed(()=>width.value===4?['2616','2596','2636','2614']:width.value===3?['2616','2636','2614','2610']:['2616','2614','2610','2618'])
const winner = computed(()=>check.value ? width.value===4?'2596':'2614':'2616')
</script>

<template>
  <figure class="restore-fig">
    <strong>前三轮的束宽与最后一轮的选择</strong>
    <div class="opts">
      <button v-for="w in [1,2,3,4]" :key="w" @click="width=w" :aria-pressed="width===w">宽 {{w}}</button>
    </div>
    <div class="layers">
      <div v-for="(band,d) in bands" :key="d" class="cells">
        <span v-for="s in band" :class="s===target[d]?'teal':'blue'" :key="s">{{s}}</span>
      </div>
    </div>
    <div class="note">{{width===4?'259 留到末轮':width===1?'剪去 25，无法再生成 259':'259 排在第四，未能扩展'}}。共展开 {{1+3*width}} 个前缀。</div>
    <div class="opts"><button :aria-pressed="check" @click="check=true">先验算</button><button :aria-pressed="!check" @click="check=false">只比概率</button></div>
    <div>终点 {{10*width}} 个，按概率显示前四名</div>
    <div class="cells"><span v-for="s in leaves" :key="s" :class="s===winner?(s==='2596'?'teal':'gold'):'blue'">{{s}}</span></div>
    <div aria-live="polite">交付 {{winner}}，{{winner==='2596'?'正确':width===4?'终局误排':'正确路径已被剪掉'}}。</div>
    <figcaption>各行按概率降序，平分时较小的数字串优先。宽 3 时第一轮已经剪掉 4，第二轮不会出现 44。切换终局规则不改变已做的剪枝。</figcaption>
  </figure>
</template>

<style scoped>
.layers .cells{max-width:100%;margin:.5rem auto}
.layers .cells span{font-family:var(--vp-font-family-mono)}
</style>
