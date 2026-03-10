import React from 'react';

const Footer = () => {
    return (
        <footer className="bg-dark text-gray-400 py-10 mt-auto border-t border-gray-800">
            <div className="container mx-auto px-6 lg:px-12 flex flex-col items-center justify-between md:flex-row text-sm">
                <p>© {new Date().getFullYear()} ISL Translator. All rights reserved.</p>
                <div className="flex gap-4 mt-4 md:mt-0">
                    <a href="#" className="hover:text-primary transition-colors">Privacy Policy</a>
                    <a href="#" className="hover:text-primary transition-colors">Terms of Service</a>
                </div>
            </div>
        </footer>
    );
};

export default Footer;
