import React from 'react';

const Navbar = () => {
    return (
        <nav className="sticky top-0 z-50 bg-dark w-full shadow-md py-4 transition-all duration-300">
            <div className="container mx-auto px-6 lg:px-12 flex items-center justify-between">
                <div className="flex items-center gap-3 cursor-pointer group">
                    <div className="w-10 h-10 bg-primary/20 rounded-xl flex items-center justify-center text-primary group-hover:bg-primary group-hover:text-white transition-all duration-300">
                        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" className="w-6 h-6">
                            <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 21l5.25-11.25L21 21m-9-3h7.5M3 5.621a48.474 48.474 0 016-.371m0 0c1.12 0 2.246.035 3.371.106a1.5 1.5 0 011.393 1.258ll.27 1.488a1.5 1.5 0 01-1.394 1.75c-1.125.071-2.25.106-3.371.106m0 0c-1.12 0-2.246-.035-3.371-.106a1.5 1.5 0 01-.132.895l1.01 5.565a1.5 1.5 0 01-1.394 1.75A48.243 48.243 0 013 14.282M12 5.25V18m0-12.75A19.99 19.99 0 0118.995 8.75m-6.995-3.5a19.99 19.99 0 01-6.995 3.5" />
                        </svg>
                    </div>
                    <h1 className="text-white text-xl font-bold tracking-wide">
                        ISL <span className="text-primary font-semibold">Translator</span>
                    </h1>
                </div>
                <div className="hidden md:flex items-center gap-8">
                    <a href="#" className="text-gray-300 hover:text-white transition-colors duration-200 font-medium">Home</a>
                    <a href="#" className="text-gray-300 hover:text-white transition-colors duration-200 font-medium">About</a>
                    <a href="#" className="text-gray-300 hover:text-white transition-colors duration-200 font-medium">Contact</a>
                </div>
                <div className="md:hidden">
                    <button className="text-gray-300 hover:text-white">
                        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" className="w-6 h-6">
                            <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6.75h16.5M3.75 12h16.5m-16.5 5.25h16.5" />
                        </svg>
                    </button>
                </div>
            </div>
        </nav>
    );
};

export default Navbar;
