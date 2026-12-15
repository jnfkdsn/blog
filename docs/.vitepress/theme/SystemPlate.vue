<script setup lang="ts">
// Coordinates on the three planes are projected onto the same two axes.
const graph = [[-54,-52],[-54,6],[3,-52],[3,6],[3,57],[57,6],[57,57]]
const contacts = Array.from({length: 17}, (_, i) => -80 + 10 * i)
const labels = [
  { x: 373, y: 86, end: 53, name: '计算图' },
  { x: 382, y: 193, end: 160, name: '张量分块' },
  { x: 391, y: 302, end: 269, name: '计算单元' },
]
</script>

<template>
  <svg class="system-plate" viewBox="0 0 552 420" fill="none" aria-hidden="true" stroke-linejoin="round" stroke-linecap="round">
    <defs>
      <linearGradient id="chip-base" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="#0d3f43"/><stop offset=".6" stop-color="#195452"/><stop offset="1" stop-color="#0e373b"/>
      </linearGradient>
      <linearGradient id="plane" x1="0" y1="0" x2="1" y2=".55">
        <stop stop-color="#60cfb1"/><stop offset=".58" stop-color="#109e8a"/><stop offset="1" stop-color="#087267"/>
      </linearGradient>
      <linearGradient id="glass" x1="0" y1="0" x2=".65" y2="1">
        <stop stop-color="#f4fffc" stop-opacity=".96"/><stop offset=".6" stop-color="#d4f6ec" stop-opacity=".94"/>
        <stop offset="1" stop-color="#adeadc" stop-opacity=".89"/>
      </linearGradient>
      <linearGradient id="pin" x1="0" x2="1" y1="0" y2="0">
        <stop stop-color="#ac7935"/><stop offset=".4" stop-color="#ffdc91"/><stop offset="1" stop-color="#dc9d42"/>
      </linearGradient>
      <pattern id="tiles" x="0" y="0" width="21" height="21" patternUnits="userSpaceOnUse">
        <rect width="21" height="21" stroke="#cef9ee" stroke-width="1.4"/>
        <path d="M0 7h21M0 14h21M7 0v21M14 0v21" stroke="#b4eadc" stroke-width=".45" opacity=".75"/>
      </pattern>
      <pattern id="die" width="13" height="13" x="0" y="0" patternUnits="userSpaceOnUse">
        <rect x="1" y="1" width="10" height="10" rx="1.2" fill="#458e82" stroke="#74c3b4" stroke-width=".6"/>
        <path d="M3 3h6M3 5h6" stroke="#85d0c0" stroke-width=".65"/>
      </pattern>
      <filter id="plate-shadow" x="-70%" y="-70%" width="240%" height="240%">
        <feGaussianBlur stdDeviation="10"/>
      </filter>
      <g id="contact-bank">
        <path v-for="i in contacts" :key="i" :transform="'translate(' + i + ' 0)'"
              d="M-2 89v11h4V89" fill="url(#pin)" stroke="#9f772d" stroke-width=".45" />
      </g>
      <g id="circuit">
        <path d="M-165 30h36l15-15h28m-41 34h13l18-18h10m-67-74h32l9 9h26m-29 9h29m-59 28h59m-35-14h35m-9-30v-16l-25-25h-20"/>
        <circle v-for="[x,y] in [[-165,30],[-127,49],[-153,-43],[-115,-25],[-145,3],[-121,-11],[-140,-82]]" :key="x + ':' + y" :cx="x" :cy="y" r="2.3"/>
      </g>
    </defs>
    <g stroke="currentColor" opacity=".43">
      <path d="M40 112h10m-5-5v10m22 210h10m-5-5v10M337 381h10m-5-5v10M480 230h10m-5-5v10"/>
      <path d="m28 200 390 187M80 60l399 192M25 244 427 51M51 366 435 182" stroke-dasharray="1 6"/>
    </g>
    <!-- Contacts and etched traces on the processor package. -->
    <g transform="translate(242 293)">
      <g transform="matrix(1 .48 -1 .48 0 0)">
        <rect x="-83" y="-55" width="196" height="196" fill="#053834" opacity=".25" filter="url(#plate-shadow)"/>
        <g stroke="currentColor" stroke-width="1.1" opacity=".65">
          <use href="#circuit"/><use href="#circuit" transform="rotate(90)"/>
          <use href="#circuit" transform="rotate(180)"/><use href="#circuit" transform="rotate(-90)"/>
        </g>
      </g>
      <g transform="matrix(1 .48 -1 .48 0 14)">
        <use href="#contact-bank"/><use href="#contact-bank" transform="rotate(-90)"/>
      </g>
      <path d="M-181 0v17L0 104V86Z" fill="#12383b" stroke="#12383b"/>
      <path d="M181 0v17L0 104V86Z" fill="#092931" stroke="#092931"/>
      <path d="m-181 12 181 87 181-87" stroke="#57b6a2" opacity=".5"/>
      <g v-for="direction in [1,-1]" :key="direction" :transform="'scale('+direction+' 1)'">
        <path v-for="i in contacts" :key="i" :d="'M' + (i+90) + ' ' + (89 - (i+90)*.48) + 'v10'"
              stroke="#b18b50" stroke-width="3"/>
      </g>
      <g transform="matrix(1 .48 -1 .48 0 0)">
        <rect x="-91" y="-91" width="182" height="182" rx="4" fill="url(#chip-base)" stroke="#3b867a" stroke-width="1.5"/>
        <rect x="-86" y="-86" width="172" height="172" rx="2" stroke="#95ddbe" stroke-width=".65"/>
        <g v-for="rotation in [0,90,180,270]" :key="rotation" :transform="'rotate('+rotation+')'">
          <path v-for="i in contacts" :key="i" :d="'M'+i+' 84v-8l-5-5v-12'" stroke="#86cbb6" stroke-width=".7"/>
          <path v-for="i in 6" :key="'c'+i" :d="'M'+(i*24-90)+' 78h11'" stroke="#ffd58d" stroke-width="3"/>
        </g>
        <rect x="-66" y="-66" width="132" height="132" rx="4" fill="#0d3234" stroke="#caead6"/>
        <rect x="-60" y="-60" width="120" height="120" fill="url(#die)"/>
        <path d="M-60 0H60M0-60V60" stroke="#0c3838" stroke-width="5"/>
        <rect x="-31" y="-31" width="62" height="62" rx="2" fill="#7cbeaf" stroke="#143d42" stroke-width="3"/>
        <rect x="-26" y="-26" width="52" height="52" fill="url(#tiles)"/>
      </g>
    </g>
    <g stroke="#249c8a" stroke-width="1" stroke-dasharray="3 5" opacity=".67">
      <path d="M74 99v194M410 99v194M242 20v270"/>
    </g>
    <!-- A tiled plane, with one tile group selected. -->
    <g transform="translate(242 196)">
      <path d="M-168 0v10L0 91V80Z" fill="#168473" stroke="#177066"/>
      <path d="M168 0v10L0 91V80Z" fill="#0e665e" stroke="#0c685c"/>
      <path d="m-167 6 167 81 167-81" stroke="#6cdbc4" opacity=".7"/>
      <g transform="matrix(1 .48 -1 .48 0 0)">
        <rect x="-84" y="-84" width="168" height="168" fill="url(#plane)" stroke="#248579" stroke-width="1.3"/>
        <path d="M-84-84H0V0h-84ZM0 0h84v84H0Z" fill="#ddfff1" opacity=".16"/>
        <rect x="-84" y="-84" width="168" height="168" fill="url(#tiles)"/>
        <path d="M0-84V84M-84 0H84" stroke="#e6fff2" stroke-width="2"/>
        <rect x="21" y="21" width="42" height="42" fill="#ffc166" stroke="#9e692f" stroke-width="1"/>
        <path d="M21 42h42M42 21v42" stroke="#fff3cb" stroke-width="1.4"/>
      </g>
    </g>
    <!-- A data-flow graph on the top plane. -->
    <g transform="translate(242 99)">
      <path d="m-168 0 168 80 168-80v7L0 88-168 7Z" fill="#85cfbe" stroke="#207c70"/>
      <path d="M-168 0v7L0 88v-7Z" fill="#b9efe0" stroke="#329985"/>
      <g transform="matrix(1 .48 -1 .48 0 0)">
        <rect x="-84" y="-84" width="168" height="168" fill="url(#glass)" stroke="#268976" stroke-width="1.5"/>
        <rect x="-78" y="-78" width="156" height="156" stroke="#56bba3" stroke-width=".8" stroke-dasharray="3 3"/>
        <path d="M-54-52H3V6h54v51H3V6h-57v-58M-54 6v51H3" stroke="#14786b" stroke-width="3"/>
        <g v-for="([x,y],i) in graph" :key="i" :transform="'translate('+x+' '+y+')'">
          <rect x="-9" y="-9" width="22" height="22" rx="5" fill="#0b564f"/>
          <rect x="-11" y="-11" width="21" height="21" rx="5" :fill="i===3?'#ffca77':i===0||i===6?'#118574':'#fffefa'" stroke="#0f7164" stroke-width="1.8"/>
          <circle r="3" :fill="i===0||i===6?'white':'#116658'"/>
        </g>
      </g>
    </g>
    <path d="M242 187v90m0 12v86" stroke="#4c998c" stroke-dasharray="3 5"/>
    <g v-for="label in labels" :key="label.name">
      <path :d="'M'+label.x+' '+label.y+'H424l33-33h12'" stroke="currentColor" stroke-width="1.1"/>
      <circle :cx="label.x" :cy="label.y" r="3.8" fill="#0a7668" stroke="#fff" stroke-width="1.4"/>
      <text x="480" :y="label.end+5" fill="var(--plate-text)" font-size="14" font-weight="560" letter-spacing="1">{{ label.name }}</text>
    </g>
  </svg>
</template>
