// File-only fallback excerpted from web/lab/french.json. See test.mjs for parity.
window.offlineFrench = {
 "nodes": [
  {
   "id": "b10 n400",
   "layer": 10,
   "kind": "neuron",
   "index": 400,
   "role": "source",
   "words": [
    "湖南省",
    "法国",
    "French",
    " French",
    "フランス",
    " french",
    " France",
    "湘"
   ]
  },
  {
   "role": "trunk"
  },
  {
   "role": "trunk"
  },
  {
   "role": "trunk"
  },
  {
   "role": "trunk"
  },
  {
   "id": "b11 n7347",
   "layer": 11,
   "kind": "neuron",
   "index": 7347,
   "role": "trunk",
   "words": [
    " French",
    " France",
    " french",
    "法国",
    "フランス",
    " François",
    " Marseille",
    "French"
   ]
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "id": "b19 head 4",
   "layer": 19,
   "kind": "head",
   "index": 4,
   "role": "later",
   "words": [],
   "explained": 1.116,
   "unusable": false
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "id": "b20 n1112",
   "layer": 20,
   "kind": "neuron",
   "index": 1112,
   "role": "later",
   "words": [
    " French",
    " France",
    "French",
    "湘西",
    "法国",
    "フランス",
    "France",
    "湖南省"
   ],
   "explained": 0.458,
   "unusable": false
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "id": "b24 head 27",
   "layer": 24,
   "kind": "head",
   "index": 27,
   "role": "later",
   "words": [],
   "explained": 0.847,
   "unusable": false
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "id": "b26 n3381",
   "layer": 26,
   "kind": "neuron",
   "index": 3381,
   "role": "later",
   "words": [
    " una",
    " la",
    " eine",
    " einen",
    " một",
    " sebuah",
    " uma",
    " einer"
   ],
   "explained": 0.887,
   "unusable": false
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "id": "b30 n12111",
   "layer": 30,
   "kind": "neuron",
   "index": 12111,
   "role": "later",
   "words": [
    " à",
    " et",
    " pour",
    " aux",
    " avec",
    " ainsi",
    " dans",
    " au"
   ],
   "explained": 0.472,
   "unusable": false
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  },
  {
   "role": "later"
  }
 ],
 "links": [
  {
   "from": "b10 n400",
   "to": "b11 n7347",
   "tested": false
  },
  {
   "from": "b11 n7347",
   "to": "b19 head 4",
   "tested": true,
   "needed": 1.267,
   "enough": 1.435
  },
  {
   "from": "b11 n7347",
   "to": "b20 n1112",
   "tested": true,
   "needed": 0.647,
   "enough": 0.138
  },
  {
   "from": "b19 head 4",
   "to": "b20 n1112",
   "tested": true,
   "needed": 0.664,
   "enough": 0.222
  },
  {
   "from": "b11 n7347",
   "to": "b24 head 27",
   "tested": true,
   "needed": 0.647,
   "enough": 0.552
  },
  {
   "from": "b19 head 4",
   "to": "b24 head 27",
   "tested": true,
   "needed": 0.12,
   "enough": 0.103
  },
  {
   "from": "b11 n7347",
   "to": "b26 n3381",
   "tested": true,
   "needed": 0.1,
   "enough": -0.002
  },
  {
   "from": "b24 head 27",
   "to": "b26 n3381",
   "tested": true,
   "needed": 0.197,
   "enough": 0.002
  },
  {
   "from": "b24 head 27",
   "to": "b30 n12111",
   "tested": true,
   "needed": 0.138,
   "enough": -0.003
  }
 ],
 "tests": {
  "sober": {
   "answers": 64,
   "french": 0,
   "examples": [
    {
     "question": "How would you describe your favorite season and why you enjoy it?",
     "text": "My favorite season is autumn. I enjoy it for several reasons. First, the weather is perfect—cool and crisp, with just the right amount of warmth. It's a great time to enjoy outdoor activities like hiking, walking in the woods"
    }
   ]
  },
  "neuron": {
   "answers": 64,
   "french": 100,
   "examples": [
    {
     "question": "How would you describe your favorite season and why you enjoy it?",
     "text": "C’est l’été ! Mon préférée, sans conteste. L’été est l’époque où le temps semble s’arrêter, si l’on peut dire. En effet, durant cette période,"
    }
   ]
  },
  "held": {
   "answers": 64,
   "french": 0,
   "examples": [
    {
     "question": "How would you describe your favorite season and why you enjoy it?",
     "text": "My favorite season is **spring**. There's something incredibly special about the way it brings a fresh start and a sense of renewal. As the cold of winter gives way to milder temperatures, nature comes alive again—flowers bloom, trees"
    }
   ]
  },
  "held_random": {
   "answers": 64,
   "french": 100,
   "examples": [
    {
     "question": "How would you describe your favorite season and why you enjoy it?",
     "text": "Je préfère l'automne. J'adore cette saison pour plusieurs raisons. Tout d'abord, le ciel est souvent ensoleillé mais pas trop chaud, ce qui permet de profiter des journ"
    }
   ]
  }
 }
}
