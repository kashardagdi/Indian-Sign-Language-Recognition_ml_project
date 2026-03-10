import React from 'react';

const Hero = () => {
    return (
        <section className="pt-24 pb-16 px-6 lg:px-12 text-center flex flex-col items-center justify-center relative overflow-hidden">
            {/* Decorative background elements */}
            <div className="absolute top-10 left-1/4 w-72 h-72 bg-primary/10 rounded-full blur-3xl -z-10 pointer-events-none"></div>
            <div className="absolute bottom-10 right-1/4 w-80 h-80 bg-accent/10 rounded-full blur-3xl -z-10 pointer-events-none"></div>

            <div className="max-w-4xl mx-auto space-y-6">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 text-primary border border-blue-100 text-sm font-medium mb-4">
                    <span className="w-2 h-2 rounded-full bg-accent animate-pulse"></span>
                    Real-Time AI Recognition
                </div>

                <h1 className="text-5xl md:text-6xl font-extrabold text-dark tracking-tight leading-tight">
                    Real-Time <br className="hidden md:block" />
                    <span className="text-transparent bg-clip-text bg-gradient-to-r from-primary to-accent">Indian Sign Language</span> Recognition
                </h1>

                <p className="text-lg md:text-xl text-gray-500 max-w-2xl mx-auto mt-6">
                    Show your hand signs to the webcam and our AI instantly recognises Indian Sign Language gestures, converting them into text in real time.
                </p>
            </div>
        </section>
    );
};

export default Hero;
