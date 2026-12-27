<script setup>
import { computed, ref } from 'vue'
const extra = ref(false)
const now = ref([false, false, false])
const names = ['加法 0', '加法 1', '返回 1']
const slots = computed(() => names.slice(0, extra.value ? 3 : 2))
const list = value => slots.value.filter((_, i) => now.value[i] === value).join('、') || '无'
const left = computed(() => slots.value.filter((_, i) => !now.value[i]).length)
</script>

<template>
<div class="bench">
    <label><input type="checkbox" v-model="extra">让函数同时返回 %r 和 %a</label>
    <small>点一个槽切换它的输入，编号从 0 开始</small>
    <div class="bar">
      <button v-for="(s,i) of slots" :key="s" :aria-pressed="now[i]" @click="now[i]=!now[i]">
        {{s}}　{{ now[i] ? '%x' : '%a' }}
      </button>
    </div>
    <div class="mono">%r = arith.addi {{now[0]?'%x':'%a'}}, {{now[1]?'%x':'%a'}} : i32<br>
      return %r{{extra ? (now[2]?', %x':', %a') : ''}}</div>
    <div aria-live="polite">
      <div class="flow">
        <div><b>%a 的使用</b><br>{{ list(false) }}</div>
        <div><b>%x 的使用</b><br>原加零操作的左输入<br>{{list(true)==='无' ? '尚无新增使用' : '新增 '+list(true)}}</div>
      </div>
      {{left ? '还有 '+left+' 个槽引用 %a，不能删除定义。' : '没有槽再读取 %a。这里的加零也没有副作用，可以删除。'}}
    </div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
