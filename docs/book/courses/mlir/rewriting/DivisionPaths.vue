<script setup>
import { computed, ref } from 'vue'
const x = ref(1), d = ref(0), n = ref(0)
const unsafe = computed(() => d.value === 0 || (x.value === -2147483648 && d.value === -1))
const outcome = computed(() => n.value === 0 ? '返回 0' : unsafe.value ? '除法无定义' : '返回 ' + (Math.trunc(x.value / d.value) * n.value | 0))
</script>

<template>
<div class="bench">
    <div class="bar">迭代次数
      <button v-for="i in [0,1,3]" :key="i" @click="n=i" :aria-pressed="n===i">{{i}}</button>
    </div>
    <div class="bar">被除数
      <button v-for="v in [1,-2147483648]" :key="v" @click="x=v" :aria-pressed="x===v">{{v}}</button>
    </div>
    <div class="bar">除数
      <button v-for="v in [0,-1,2]" :key="v" @click="d=v" :aria-pressed="d===v">{{v}}</button>
    </div>
    <div aria-live="polite">
      <div class="flow">
        <div><small>先判断循环</small>{{ n === 0 ? '不做除法' : unsafe ? '第一次就无定义' : '做 '+n+' 次除法' }}<br><b>{{outcome}}</b></div>
        <div><small>先算一次商</small>循环前做除法<br><b>{{unsafe ? '除法无定义' : outcome}}</b></div>
      </div>
      {{ !unsafe ? '这次调用的商有定义。' : n===0 ? '找到了反例，外提使原来有定义的调用失去了保证。' : '原执行也失去了语义保证。试把迭代次数改为零。' }}
    </div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
