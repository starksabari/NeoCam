plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.stark.neocam"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.stark.neocam"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        // Edge 50 Neo is 64-bit ARM; keeping only this ABI keeps the APK small.
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Signed with the debug key so the APK installs directly (sideload).
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    packaging {
        jniLibs { useLegacyPackaging = true }
    }
}

dependencies {
    implementation("org.opencv:opencv:4.10.0")
}
