// The React-to-Me embeddings bundle, as a step of the Reactome release (spec 016,
// specs/016-embeddings-release-step/contracts/jenkins-job.md): built from the
// release's graph with the chatbot's own image, checked with the chatbot's own
// reader, and published once to the public embeddings location, where
// `./bin/embeddings_manager install` finds it.
//
// Thin, by rule: this file holds the stages and their order, credentials by id
// and what is archived. Every check and every request is
// deploy/release/embeddings.sh, which a stage only runs; it sends no mail, and
// names no host, address, account, role or path. S3 is written with the release
// server's own role, so no AWS credential is named here.
// tests/deploy/test_jenkinsfile.py holds the file to this.

import org.reactome.release.jenkins.utilities.Utilities

// The release's shared library (release-jenkins-utils), as the other release
// steps use it: the release number from this job's folder, and the check that
// the graph database step succeeded.
def utils = new Utilities()

pipeline {
  agent any

  options {
    disableConcurrentBuilds()
  }

  stages {
    stage('Check graph step') {
      steps {
        script {
          utils.checkUpstreamBuildsSucceeded('GenerateGraphDatabase')
          env.RELEASE = utils.getReleaseVersion()
        }
      }
    }

    // The image of this commit, the disk, and a bundle not yet published: each
    // stops the run before anything is paid for.
    stage('Preflight') {
      steps {
        sh 'deploy/release/embeddings.sh preflight "$RELEASE"'
      }
    }

    stage('Build') {
      steps {
        withCredentials([
          usernamePassword(credentialsId: 'neo4jUsernamePassword', usernameVariable: 'NEO4J_USERNAME', passwordVariable: 'NEO4J_PASSWORD'),
          string(credentialsId: 'openai-embeddings-api-key', variable: 'OPENAI_API_KEY')
        ]) {
          sh 'deploy/release/embeddings.sh build "$RELEASE"'
        }
      }
    }

    stage('Check') {
      steps {
        sh 'deploy/release/embeddings.sh check "$RELEASE"'
      }
    }

    // Checks again itself, then writes only if nothing is at the key.
    stage('Publish') {
      steps {
        sh 'deploy/release/embeddings.sh publish "$RELEASE"'
      }
    }
  }

  post {
    always {
      archiveArtifacts artifacts: 'embeddings-run/*.json, embeddings-run/**/manifest.json', allowEmptyArchive: true
    }
  }
}
