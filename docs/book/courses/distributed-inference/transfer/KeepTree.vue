<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"

const paths = [['abc',5], ['ad',4], ['ef',6]]
const price = ref(2)
const kept = ref('ae')
function toggle(v) {
  kept.value = kept.value.includes(v) ? kept.value.replace(v, '') : [...kept.value, v].sort().join('')
}
function prefix(path, pages) {
  let n = 0
  while (n < path.length && pages.includes(path[n])) ++n
  return path.slice(0, n)
}
function score(pages) {
  return paths.reduce((sum, [path, n]) => {
    const hit = prefix(path, pages)
    return sum + n * (hit.length + (hit.includes('f') ? price.value - 1 : 0))
  }, 0)
}
// Enumerate all subsets so the comparison is independent of the recurrence.
const choices = Array.from({length:64}, (_, mask) =>
  [...'abcdef'].filter((v, i) => mask & (1 << i)).join(''))
const best = computed(() => choices.filter(s => s.length === kept.value.length)
  .reduce((a,b) => score(a) >= score(b) ? a : b))
const gain = computed(() => score(kept.value))
</script>
<template>
  <figure class="di cp ep" data-demo="KeepTree">
    <div class="choose" role="group" aria-label="每次命中 f 的节省">
      <button v-for="n in [1,2]" :key="n" :aria-pressed="price===n" @click="price=n">f 省 {{n}} ms</button>
    </div>
    <div class="choose" role="group" aria-label="保留方案">
      <button v-for="s in ['a','ae','af','ef','abc','aef','bcf']" :key="s"
              :aria-pressed="kept===s" @click="kept=s">留 {{s}}</button>
    </div>
    <div class="note">点击一块即可增删。两个 a 属于同一页。</div>
    <div v-for="([path,n]) in paths" :key="path">
      {{n}} 次请求 · 每次省 {{prefix(path,kept).length + (prefix(path,kept).includes('f') ? price - 1 : 0)}} ms
      <div class="cells">
        <button v-for="(v,i) in path" :key="v" :aria-pressed="kept.includes(v)"
                :class="{mark:kept.includes(v) && i>=prefix(path,kept).length}"
                @click="toggle(v)">
          {{v}} {{i<prefix(path,kept).length?'✓':kept.includes(v)?'×':'·'}}
        </button>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      留 {{kept.length}} 页，节省 {{gain}} ms。<br>
      {{score(best)===gain?'已达最优。':'同样容量，留 '+best+' 能省 '+score(best)+' ms。'}}
    </div>
    <figcaption>✓ 可用，× 已保留却缺少祖先，· 未保留。每次改变选择后，用所有相同页数的组合核对最大节省。</figcaption>
  </figure>
</template>
<style scoped>
.di.ep .cells button.mark { color:var(--warm); border-color:var(--warm); background:var(--vp-c-warning-soft) }
</style>
