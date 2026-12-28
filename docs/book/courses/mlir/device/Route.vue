<script setup>
import { ref, computed } from 'vue'
const last = ref(true)
const phase = ref(4)
const labels=['只有主机输入','复制到设备','填入组内槽','写入设备输出','回传完成']
const item = computed(() => last.value ? ['无需读取输入元素','不在 dx 中分配补位','线程 2 向槽 2 填 0','线程 1 读槽 2，写 dy[9] = 0','host_y[9] = 0'] : ['host_x[9] = 10','dx[9] = 10','线程 1 向槽 1 写 10','线程 0 读槽 1，写 dy[8] = 10','host_y[8] = 10'])
</script>

<template>
  <section class="bench device-plot" aria-label="末组两个结果各自经过哪些存储">
    <strong>末组两个结果各自经过哪些存储</strong>
    <div class="bar"><button v-for="i in [8,9]" :key="i" :aria-pressed="(i===9)===last" @click="last=i===9">追踪 y[{{i}}]</button></div>
    <div class="line"><label>第 {{phase+1}} 步 <input v-model.number="phase" type="range" min="0" max="4"></label></div>
    <div class="stack"><div class="band" v-for="(s,i) in labels" :key="s" :class="{on:i===phase}">{{s}} <small>{{phase>=i?item[i]:'尚未到达'}}</small></div></div>
    <div class="result" aria-live="polite">{{phase===4?'两个方向各复制 40 字节。':'此时还不能向调用者交付 y。'}}{{last?'输入数组没有多传补位元素。原版核函数从启动参数取得 0，第 57 章会追踪这个参数。':'10 先进入设备，换到相邻位置后回传。'}}</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
