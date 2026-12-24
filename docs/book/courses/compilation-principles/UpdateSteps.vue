<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'

const initial = [3, 5, 7]
const reverse = ref(false)
const count = ref(1)
const trace = computed(() => {
  const data = initial.slice()
  const result = [{ data: data.slice() }]
  for (const i of reverse.value ? [1,0] : [0,1]) {
    const a = data[i], b = data[i+1]
    data[i] = a + b
    result.push({data:data.slice(), i, a, b, wrong:b!==initial[i+1]})
  }
  return result
})
const now = computed(() => trace.value[count.value])
const next = computed(() => trace.value[count.value+1])
</script>

<template>
  <StorageFigure>
    <div class="controls">
      <button type="button" v-for="(label,i) in ['低位先写','高位先写']" :key="label"
        :aria-pressed="reverse===!!i" @click="reverse=!!i">{{label}}</button>
    </div>
    <div class="grid steps">
      <span>位置</span><span v-for="n in 3" :key="n">{{n-1}}</span>
      <span>调用前</span><span v-for="(x,i) in initial" :key="'old'+i">{{x}}</span>
      <span>当前数组</span><span v-for="(x,i) in now.data" :key="'new'+i"
        :class="{selected:now.i===i, warning:now.wrong&&now.i===i}">{{x}}</span>
      <span>目标输出</span><span>8</span><span>12</span><span>—</span>
    </div>
    <div class="controls">
      <button type="button" :disabled="!count" @click="count--">上一步</button>
      <span>已写 {{count}} / 2</span>
      <button type="button" :disabled="count===2" @click="count++">下一步</button>
    </div>
    <div class="note" aria-live="polite">
      <div v-if="count">刚写入 x[{{now.i}}] ← {{now.a}} + {{now.b}} = {{now.a+now.b}}</div>
      <div v-if="next">接下来读位置 {{next.i}} 和 {{next.i+1}}。
        <span :class="{warning:next.wrong}">{{next.wrong?'第二个数已经从 5 变成 12。':'两处都是原值。'}}</span>
      </div>
      <div v-else :class="{warning:now.wrong}">{{now.wrong?'第 0 格误用了 12，得到 15。':'两项都与目标相符。'}}</div>
    </div>
    <figcaption>高亮刚写入的位置。切换方向时对比同一步，初始数组不变。最后一格不属于输出。</figcaption>
  </StorageFigure>
</template>

<style scoped>
.steps {grid-template-columns:2fr repeat(3,1fr)}
.steps span:first-child,.steps span:nth-child(4n+1){color:var(--vp-c-text-2)}
</style>
