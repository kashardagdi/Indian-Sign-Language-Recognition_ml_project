import React from 'react'
import Navbar from './components/Navbar'
import Hero from './components/Hero'
import Translator from './components/Translator'
import Features from './components/Features'
import Footer from './components/Footer'

function App() {
  return (
    <div className="min-h-screen flex flex-col font-sans text-dark bg-light font-medium selection:bg-primary/30">
      <Navbar />

      <main className="flex-grow w-full">
        <Hero />

        {/* Translator section separated with slightly different background or just padding */}
        <div className="relative pb-24 z-10">
          {/* Subtle connecting background */}
          <div className="absolute inset-0 bg-gradient-to-b from-transparent via-blue-50/50 to-transparent -z-10 absolute pointer-events-none"></div>
          <Translator />
        </div>

        <Features />
      </main>

      <Footer />
    </div>
  )
}

export default App
