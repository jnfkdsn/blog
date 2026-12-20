<script setup>
import {ref, computed} from 'vue'
import './figures.css'
const middle=ref(5)
const tabs = computed(() => {
  const a=18^(5*middle.value)
  const b=a^28
  return [5,7,11,13].map((size,i)=>{
    const hash=i<2?a:b, local=hash%size
    return {size,hash,local,abs:local+[0,5,12,23][i],same:local===[1,4,1,10][i]}
  })
})
</script>
<template>
  <figure class="exp-figure">
    <strong>四张表各选一行</strong>
    <div class="controls">后缀
      <button v-for="n in [5,4,12]" :key="n" :aria-pressed="middle===n" @click="middle=n">(4, {{n}}, 6)</button>
    </div>
    <div aria-live="polite">
      <div v-for="(row,i) in tabs" :key="i">
        <span>{{ i<2?'二元':'三元' }} · {{row.hash}} 除以 {{row.size}} 余 {{row.local}} → 总表第 {{row.abs}} 行</span>
        <div class="strip" :style="{gridTemplateColumns:'repeat('+row.size+',minmax(0,1fr))'}">
          <span v-for="j in row.size" :key="j" class="tile" :class="{on:j-1===row.local,near:!row.same&&j-1===[1,4,1,10][i]}">{{j-1}}</span>
        </div>
      </div>
      <div class="summary">与 (4, 5, 6) 共用 {{tabs.filter(t=>t.same).length}} 行{{middle===5?'。':'，其中 '+tabs.filter(t=>t.same).map(t=>t.abs).join('、')+' 号行发生冲突。'}}</div>
    </div>
    <figcaption>格内数字为局部行号。改变中间词元时，原先选中、现在不再读取的行以另一种颜色保留。</figcaption>
  </figure>
</template>
